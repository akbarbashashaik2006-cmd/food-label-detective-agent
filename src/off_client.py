"""
Open Food Facts API client with caching and fallback chaining.

Provides a unified interface to fetch product data from the Open Food Facts
API, with a local JSON file cache (24-hour TTL) and a CSV fallback for
offline or demo usage.
"""

from __future__ import annotations

import json
import os
import time
import csv
from pathlib import Path
from typing import Optional

import openfoodfacts

from src.utils import normalize_barcode, validate_barcode, compute_completeness
from src.models import ProductData


# ─────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
CACHE_DIR: Path = PROJECT_ROOT / "data" / ".cache"
CSV_FALLBACK: Path = PROJECT_ROOT / "data" / "sample_products.csv"
USER_AGENT: str = "FoodLabelDetective/1.0 (IIT Mandi student project)"

REQUESTED_FIELDS: list[str] = [
    "code",
    "product_name",
    "product_name_en",
    "brands",
    "categories_tags",
    "ingredients_text",
    "ingredients_text_en",
    "ingredients",
    "ingredients_analysis_tags",
    "additives_tags",
    "nutriments",
    "nutriscore_grade",
    "nutrition_grades",
    "nova_group",
    "nova_groups_tags",
    "allergens_tags",
    "traces_tags",
    "labels_tags",
    "labels_hierarchy",
    "serving_size",
    "image_front_url",
    "image_url",
    "completeness",
]

_CACHE_TTL_SECONDS: int = 24 * 60 * 60  # 24 hours


# ─────────────────────────────────────────────
#  CSV → OFF-style dict converter
# ─────────────────────────────────────────────

def _csv_row_to_off_dict(row: dict[str, str]) -> dict:
    """
    Convert a CSV row (from sample_products.csv) into a dict that
    mimics the Open Food Facts API response structure so downstream
    code can treat it identically.

    Expected CSV columns:
        barcode, name, brand, ingredients, sugar_100g, fat_100g,
        salt_100g, nova_group, nutriscore, allergens, labels
    """
    nutriments: dict[str, float] = {}
    for csv_key, off_key in [
        ("sugar_100g", "sugars_100g"),
        ("fat_100g", "fat_100g"),
        ("salt_100g", "salt_100g"),
    ]:
        raw_val = row.get(csv_key, "").strip()
        if raw_val:
            try:
                nutriments[off_key] = round(float(raw_val), 2)
            except (ValueError, TypeError):
                pass

    # Parse allergens — comma-separated in the CSV, needs 'en:' prefix
    allergens_raw = row.get("allergens", "").strip()
    allergens_tags: list[str] = []
    if allergens_raw:
        allergens_tags = [
            f"en:{a.strip().lower()}"
            for a in allergens_raw.split(",")
            if a.strip()
        ]

    # Parse labels
    labels_raw = row.get("labels", "").strip()
    labels_tags: list[str] = []
    if labels_raw:
        labels_tags = [
            f"en:{lb.strip().lower()}"
            for lb in labels_raw.split(",")
            if lb.strip()
        ]

    # Nova group
    nova_raw = row.get("nova_group", "").strip()
    nova_group: int | None = None
    if nova_raw:
        try:
            nova_group = int(nova_raw)
        except (ValueError, TypeError):
            pass

    # Nutriscore
    nutriscore = row.get("nutriscore", "").strip().lower() or None

    # Image URL — now stored directly in the CSV
    image_url = row.get("image_url", "").strip() or None

    return {
        "code": row.get("barcode", "").strip(),
        "product_name": row.get("name", "").strip(),
        "brands": row.get("brand", "").strip(),
        "ingredients_text": row.get("ingredients", "").strip(),
        "nutriments": nutriments,
        "nutriscore_grade": nutriscore,
        "nova_group": nova_group,
        "allergens_tags": allergens_tags,
        "traces_tags": [],
        "labels_tags": labels_tags,
        "categories_tags": [],
        "ingredients_analysis_tags": [],
        "image_front_url": image_url,
        "image_url": image_url,
    }


# ─────────────────────────────────────────────
#  OFFClient
# ─────────────────────────────────────────────

class OFFClient:
    """
    High-level client for the Open Food Facts API.

    Features
    --------
    - Barcode lookup with per-barcode JSON cache (24-hour TTL).
    - Free-text product search.
    - CSV fallback for offline / demo use.
    - ``get_with_fallback`` chains all three strategies.
    """

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        csv_fallback: Path | str | None = None,
    ) -> None:
        self.api = openfoodfacts.API(user_agent=USER_AGENT)
        self.cache_dir: Path = Path(cache_dir) if cache_dir else CACHE_DIR
        self.csv_fallback: Path = Path(csv_fallback) if csv_fallback else CSV_FALLBACK

        # Ensure the cache directory exists (parents too).
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            # Non-fatal — cache will simply miss on reads.
            pass

    # ── public: barcode lookup ───────────────────

    def get_by_barcode(self, code: str) -> dict | None:
        """
        Fetch a product by barcode from the OFF API.

        Returns the raw API response dict, or ``None`` if the product
        was not found or a network error occurred.  Results are cached
        for 24 hours.
        """
        code = normalize_barcode(code)
        if not code:
            return None

        # 1. Check cache
        cached = self._read_cache(code)
        if cached is not None:
            return cached

        # 2. Call API
        try:
            result = self.api.product.get(code, fields=REQUESTED_FIELDS)
        except Exception:
            return None

        if not result:
            return None

        if isinstance(result, dict) and "product" in result:
            product = result.get("product") or {}
        else:
            product = result

        if not product or not isinstance(product, dict):
            return None

        # The API may return an empty dict or a dict without meaningful data
        if not (product.get("product_name") or product.get("code")):
            return None

        # 3. Cache and return
        self._write_cache(code, product)
        return product

    # ── public: text search ──────────────────────

    def search_by_name(self, query: str, page_size: int = 5) -> list[dict]:
        """
        Search products by free-text query.

        Returns up to *page_size* result dicts with full field data.
        Returns an empty list on error.
        """
        if not query or not query.strip():
            return []

        try:
            results = self.api.product.text_search(query)
        except Exception:
            return []

        if not results:
            return []

        # text_search may return a generator, list, or dict with 'products'
        if isinstance(results, dict):
            products = results.get("products", [])
        elif hasattr(results, "__iter__"):
            products = list(results)
        else:
            return []

        # For each search hit, try to get full product data (with image) via barcode
        full_products: list[dict] = []
        query_lower = query.strip().lower()
        for p in products[:page_size * 2]:  # fetch more candidates to pick best
            code = str(p.get("code") or p.get("id", "")).strip()
            if code:
                full = self.get_by_barcode(code)
                if full and (full.get("product_name") or full.get("product_name_en")):
                    full_products.append(full)
                    if len(full_products) >= page_size:
                        break
            else:
                # No barcode available, use the search result as-is if it has a name
                if p.get("product_name") or p.get("product_name_en"):
                    full_products.append(p)

        # Sort by name similarity — prefer results whose name contains the query terms
        def relevance(prod: dict) -> int:
            name = (prod.get("product_name") or prod.get("product_name_en") or "").lower()
            return sum(1 for word in query_lower.split() if word in name)

        full_products.sort(key=relevance, reverse=True)
        return full_products[:page_size]

    # ── public: CSV fallback ─────────────────────

    def get_from_csv(
        self,
        code: str = "",
        name_hint: str = "",
    ) -> dict | None:
        """
        Look up a product in the local CSV fallback file.

        Matches first by barcode, then by substring match on the
        product name.  Returns an OFF-style dict or ``None``.
        """
        if not self.csv_fallback.is_file():
            return None

        code = normalize_barcode(code) if code else ""
        name_hint_lower = name_hint.strip().lower()

        try:
            with open(self.csv_fallback, newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)

                # First pass: exact barcode match
                name_match: dict | None = None
                for row in reader:
                    row_barcode = normalize_barcode(row.get("barcode", "").strip())

                    # Barcode match is highest priority — return immediately
                    if code and row_barcode == code:
                        return _csv_row_to_off_dict(row)

                    # Track first name match as fallback
                    if (
                        name_match is None
                        and name_hint_lower
                        and name_hint_lower in row.get("name", "").lower()
                    ):
                        name_match = _csv_row_to_off_dict(row)

                return name_match

        except (OSError, csv.Error, KeyError, UnicodeDecodeError):
            return None

    # ── public: chained fallback ─────────────────

    def get_with_fallback(
        self,
        code: str = "",
        name_hint: str = "",
    ) -> tuple[dict | None, str]:
        """
        Try every available data source in priority order.

        Returns
        -------
        tuple[dict | None, str]
            (product_dict, source_tag)  where *source_tag* is one of
            ``'api_barcode'``, ``'api_search'``, ``'local_csv'``, or
            ``'not_found'``.
        """
        # Strategy 1: API barcode lookup
        if code and code.strip():
            result = self.get_by_barcode(code)
            if result:
                return result, "api_barcode"

        # Strategy 2: Local CSV name match.  The bundled catalog has curated
        # demo products and known image URLs, so it should win for searches
        # such as "Maggi" and "Parle-G" before broader API search results.
        if name_hint and name_hint.strip():
            csv_result = self.get_from_csv(name_hint=name_hint)
            if csv_result:
                return csv_result, "local_csv"

        # Strategy 3: API text search with name hint (returns full product data)
        if name_hint and name_hint.strip():
            search_results = self.search_by_name(name_hint, page_size=3)
            for candidate in search_results:
                if candidate.get("product_name") or candidate.get("product_name_en"):
                    return candidate, "api_search"

        # Strategy 4: Local CSV fallback by barcode when API lookup missed.
        csv_result = self.get_from_csv(code=code, name_hint=name_hint)
        if csv_result:
            return csv_result, "local_csv"

        return None, "not_found"

    # ── private: cache I/O ───────────────────────

    def _read_cache(self, code: str) -> dict | None:
        """
        Read a cached product JSON file if it exists and is younger
        than 24 hours.
        """
        cache_file = self.cache_dir / f"{code}.json"
        if not cache_file.is_file():
            return None

        try:
            age = time.time() - cache_file.stat().st_mtime
            if age >= _CACHE_TTL_SECONDS:
                # Stale — delete and miss
                try:
                    cache_file.unlink()
                except OSError:
                    pass
                return None

            with open(cache_file, encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else None

        except (OSError, json.JSONDecodeError, ValueError):
            return None

    def _write_cache(self, code: str, data: dict) -> None:
        """Write a product dict to the cache as a JSON file."""
        cache_file = self.cache_dir / f"{code}.json"
        try:
            with open(cache_file, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
        except (OSError, TypeError, ValueError):
            # Non-fatal — next request will just re-fetch.
            pass
