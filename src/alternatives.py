"""
Healthier swaps: suggest better products from the same food category.

Uses the free Open Food Facts search service (search.openfoodfacts.org), which
returns nutrition data with each hit, so every candidate is scored with the
same transparent health score as the product being investigated. Only
candidates that beat it by a clear margin are suggested.

Results are cached on disk for 7 days per category, so repeat cases are instant
and the public service is not hammered.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from src.health_score import compute_health_score
from src.models import ProductData
from src.preprocessing import normalize_product

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / ".cache" / "swaps"
SEARCH_URL = "https://search.openfoodfacts.org/search"
PRODUCT_URL = "https://world.openfoodfacts.org/api/v2/product/{code}"
HEADERS = {"User-Agent": "FoodLabelDetective/2.0 (open-source food label checker)"}
CACHE_TTL = 7 * 24 * 3600
MIN_GAIN = 10  # a swap must score at least this many points higher

_FIELDS = (
    "code,product_name,product_name_en,brands,nutrition_grades,nova_group,nutriments,"
    "ingredients_text,ingredients_text_en,categories,additives_tags,lc"
)

# When a product has no Open Food Facts categories (local catalog, photo cases),
# guess one from its name. Ordered: first match wins.
NAME_TO_CATEGORY = [
    (r"noodle|ramen|maggi|yippee", "en:instant-noodles"),
    (r"cola|soda|soft drink|sprite|fanta|thums up|limca|7up|pepsi", "en:sodas"),
    (r"juice|nectar|aamras|fruit drink|real fruit", "en:fruit-juices"),
    (r"energy drink|red bull|monster", "en:energy-drinks"),
    (r"hazelnut|nutella|chocolate spread|cocoa spread", "en:hazelnut-spreads"),
    (r"peanut butter", "en:peanut-butters"),
    (r"biscuit|cookie|parle|marie|digestive|bourbon|oreo", "en:biscuits"),
    (r"wafer|kitkat|kit kat", "en:wafers"),
    (r"dark chocolate", "en:dark-chocolates"),
    (r"chocolate|dairy milk|5 star|munch", "en:chocolates"),
    (r"chips|crisps|wafers|lays|kurkure|nachos", "en:chips-and-fries"),
    (r"bhujia|namkeen|mixture|sev|chivda", "en:salty-snacks"),
    (r"muesli|granola", "en:mueslis"),
    (r"cornflakes|corn flakes|cereal|chocos", "en:breakfast-cereals"),
    (r"oats", "en:rolled-oats"),
    (r"yog(h)?urt|curd|dahi", "en:yogurts"),
    (r"ice cream|glac[eé]|kulfi", "en:ice-creams"),
    (r"ketchup", "en:ketchup"),
    (r"mayonnaise|mayo", "en:mayonnaises"),
    (r"bread|pav|bun", "en:breads"),
    (r"soan papdi|ladoo|laddu|barfi|halwa|sweet", "en:confectioneries"),
    (r"paneer butter|curry|masala|ready to eat", "en:meals"),
    (r"milk", "en:milks"),
    (r"water", "en:waters"),
]
_INDIA_PREFIX = "890"


def guess_category(product: ProductData) -> str | None:
    """
    The category to search for swaps.

    The curated name map wins (Open Food Facts category lists are not reliably
    ordered and sometimes mix languages); otherwise the last plain-English
    category tag is used.
    """
    name = f"{product.name} {product.brand}".lower()
    for pattern, category in NAME_TO_CATEGORY:
        if re.search(rf"\b(?:{pattern})", name):
            return category
    english = [
        c for c in (product.categories or [])
        if c.startswith("en:") and c[3:].replace("-", "").isascii()
    ]
    if english:
        return english[-1]
    return None


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"


def _cached(key: str):
    path = _cache_path(key)
    try:
        if path.is_file() and time.time() - path.stat().st_mtime < CACHE_TTL:
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return None


def _store(key: str, value) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(key).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def _search(query: str, page_size: int = 40, timeout: float = 12.0) -> list[dict]:
    cached = _cached(query)
    if cached is not None:
        return cached
    try:
        resp = requests.get(
            SEARCH_URL,
            params={"q": query, "page_size": page_size, "sort_by": "-popularity_key", "fields": _FIELDS},
            headers=HEADERS, timeout=timeout,
        )
        resp.raise_for_status()
        hits = resp.json().get("hits", []) or []
    except (requests.RequestException, ValueError):
        return []
    _store(query, hits)
    return hits


def _image_for(code: str) -> str:
    """Front image URL for one product (small, cached)."""
    key = f"img:{code}"
    cached = _cached(key)
    if cached is not None:
        return cached
    url = ""
    try:
        resp = requests.get(
            PRODUCT_URL.format(code=code),
            params={"fields": "image_front_small_url,image_front_url"},
            headers=HEADERS, timeout=6,
        )
        if resp.ok:
            prod = resp.json().get("product") or {}
            url = prod.get("image_front_small_url") or prod.get("image_front_url") or ""
    except (requests.RequestException, ValueError):
        url = ""
    _store(key, url)
    return url


def _clean_brand(raw) -> str:
    if isinstance(raw, list):
        raw = ", ".join(str(b) for b in raw[:2])
    return re.sub(r"\b[a-z]{2}:", "", str(raw or "")).strip(" ,")


def _hit_to_raw(hit: dict) -> dict:
    raw = dict(hit)
    raw["brands"] = _clean_brand(hit.get("brands"))
    raw["categories_tags"] = hit.get("categories") or []
    raw["product_name"] = hit.get("product_name_en") or hit.get("product_name") or ""
    return raw


def _is_readable(name: str) -> bool:
    """Skip names that are empty or mostly non-Latin (the app's audience reads English)."""
    if not name or len(name) < 3:
        return False
    latin = sum(1 for ch in name if ch.isascii())
    return latin / len(name) > 0.8


def find_swaps(product: ProductData, current_score: int | None, limit: int = 3) -> dict:
    """
    Healthier products from the same category.

    Returns ``{"category": str|None, "swaps": [ {name, brand, code, score, label,
    color, nutriscore, nova, image, why} ], "searched": bool}``.
    """
    category = guess_category(product)
    result = {"category": category, "swaps": [], "searched": False}
    if not category:
        return result

    queries = []
    if str(product.barcode or "").startswith(_INDIA_PREFIX):
        queries.append(f'categories:"{category}" AND countries:"en:india"')
    queries.append(f'categories:"{category}" AND lc:en AND nutrition_grades:(a OR b OR c)')
    queries.append(f'categories:"{category}" AND lc:en')

    baseline = current_score if current_score is not None else 50
    seen: set[str] = {str(product.barcode or "")}
    seen_names: set[str] = set()
    candidates = []
    for query in queries:
        hits = _search(query)
        result["searched"] = True
        for hit in hits:
            code = str(hit.get("code") or "")
            raw = _hit_to_raw(hit)
            name = raw["product_name"].strip()
            # "Coca-Cola Zero 500ml" and "Coca-Cola Zero Sugar" count as the same product
            key = " ".join(re.sub(r"[^a-z ]", " ", name.lower()).split()[:2])
            if not code or code in seen or key in seen_names or not _is_readable(name) or not key:
                continue
            if raw["brands"] and not _is_readable(raw["brands"]):
                continue
            if re.search(r"\b(powder|mix|flavou?ring)\b", key):  # per-100 g values of powders mislead
                continue
            cand = normalize_product(raw, "openfoodfacts")
            hs = compute_health_score(cand)
            if hs.score is None or hs.basis != "nutrition" or hs.score < baseline + MIN_GAIN:
                continue
            seen.add(code)
            seen_names.add(key)
            candidates.append((hs, cand))
        if len(candidates) >= limit:
            break

    # Search results are ordered by popularity: keep that order so the swaps are
    # products people can actually find, not obscure items with perfect numbers.
    top = candidates[:limit]
    with ThreadPoolExecutor(max_workers=3) as pool:
        images = list(pool.map(lambda pair: _image_for(pair[1].barcode), top))

    current = product.nutriments or {}
    for (hs, cand), image in zip(top, images):
        result["swaps"].append({
            "name": cand.name,
            "brand": cand.brand,
            "code": cand.barcode,
            "score": hs.score,
            "label": hs.label,
            "color": hs.color,
            "nutriscore": cand.nutriscore,
            "nova": cand.nova_group,
            "image": image,
            "why": _why_better(current, cand.nutriments, product.nova_group, cand.nova_group),
        })
    return result


def _why_better(current: dict, other: dict, nova_now, nova_alt) -> list[str]:
    reasons = []
    for key, label in (("sugar_100g", "sugar"), ("salt_100g", "salt"), ("saturated_fat_100g", "saturated fat")):
        a, b = current.get(key), other.get(key)
        if a is None or b is None or a <= 0:
            continue
        drop = (a - b) / a
        if drop >= 0.25:
            reasons.append(f"{round(drop * 100)}% less {label}")
    if nova_now == 4 and nova_alt and nova_alt < 4:
        reasons.append("not ultra-processed")
    return reasons[:3]
