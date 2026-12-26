"""
Preprocessing — normalize raw Open Food Facts responses into ProductData.

This module acts as the bridge between the raw API / CSV dictionaries and
the strongly-typed ``ProductData`` dataclass used by the rest of the
pipeline.  Every field is extracted defensively so that incomplete or
malformed upstream data never causes a crash.
"""

from __future__ import annotations

from src.models import ProductData
from src.utils import (
    normalize_text,
    parse_ingredients_text,
    clean_tags,
    extract_nutriments,
    extract_claims,
    compute_completeness,
)


def normalize_product(
    raw: dict,
    data_source: str = "openfoodfacts",
) -> ProductData:
    """
    Convert a raw OFF-style dict into a validated ``ProductData`` instance.

    Parameters
    ----------
    raw : dict
        Raw product dictionary — typically from the OFF API, CSV fallback,
        or the local JSON cache.
    data_source : str
        Label for the origin of the data (e.g. ``'api_barcode'``,
        ``'local_csv'``, ``'ocr'``).

    Returns
    -------
    ProductData
        A fully populated dataclass with safe defaults for every missing
        field.
    """
    if not raw or not isinstance(raw, dict):
        return ProductData(data_source=data_source)

    # ── Name ─────────────────────────────────────
    name: str = (
        raw.get("product_name")
        or raw.get("product_name_en")
        or "Unknown Product"
    )
    # Keep the original casing for display ("Parle-G", "KitKat"); only tidy whitespace.
    name = " ".join(str(name).split()) or "Unknown Product"

    # ── Brand ────────────────────────────────────
    brand: str = raw.get("brands", "") or ""
    brand = brand.strip()

    # ── Barcode ──────────────────────────────────
    barcode: str = str(raw.get("code", "")).strip()

    # ── Categories ───────────────────────────────
    categories: list[str] = clean_tags(raw.get("categories_tags", []))

    # ── Ingredients ──────────────────────────────
    ingredients_text: str = (
        raw.get("ingredients_text_en")  # prefer English when OFF has it
        or raw.get("ingredients_text")
        or ""
    )
    ingredients_text = ingredients_text.strip()

    ingredients_list: list[str] = parse_ingredients_text(ingredients_text)

    ingredients_analysis_tags: list[str] = clean_tags(
        raw.get("ingredients_analysis_tags", [])
    )

    additives: list[str] = clean_tags(raw.get("additives_tags", []) or raw.get("additives", []))

    # ── Nutriments ───────────────────────────────
    nutriments: dict[str, float] = extract_nutriments(
        raw.get("nutriments", {}) or {}
    )

    # ── Nutriscore ───────────────────────────────
    nutriscore: str | None = (
        raw.get("nutriscore_grade")
        or raw.get("nutrition_grades")
        or None
    )
    if nutriscore is not None:
        nutriscore = str(nutriscore).strip().lower()
        # Validate it's a recognized grade (a-e)
        if nutriscore not in ("a", "b", "c", "d", "e"):
            nutriscore = None

    # ── NOVA group ───────────────────────────────
    nova_group: int | None = _safe_nova_group(raw)

    # ── Allergens & traces ───────────────────────
    allergens: list[str] = clean_tags(raw.get("allergens_tags", []))
    traces: list[str] = clean_tags(raw.get("traces_tags", []))

    # ── Labels & front-of-pack claims ────────────
    labels: list[str] = clean_tags(raw.get("labels_tags", []))
    front_claims: list[str] = extract_claims(name, labels)

    # ── Image URL ────────────────────────────────
    image_url: str | None = (
        raw.get("image_front_url")
        or raw.get("image_url")
        or None
    )
    if image_url is not None:
        image_url = str(image_url).strip()
        if not image_url:
            image_url = None

    # ── Data completeness ────────────────────────
    data_completeness: float = compute_completeness(raw)

    # ── Assemble ─────────────────────────────────
    return ProductData(
        barcode=barcode,
        name=name,
        brand=brand,
        categories=categories,
        ingredients_text=ingredients_text,
        ingredients_list=ingredients_list,
        ingredients_analysis_tags=ingredients_analysis_tags,
        additives=additives,
        nutriments=nutriments,
        nutriscore=nutriscore,
        nova_group=nova_group,
        allergens=allergens,
        traces=traces,
        labels=labels,
        front_claims=front_claims,
        image_url=image_url,
        data_completeness=data_completeness,
        data_source=data_source,
    )


# ─────────────────────────────────────────────
#  Internal helpers
# ─────────────────────────────────────────────

def _safe_nova_group(raw: dict) -> int | None:
    """
    Extract and validate the NOVA group (1-4) from a raw product dict.

    Tries ``nova_group`` first, then falls back to parsing the first
    entry in ``nova_groups_tags`` (e.g. ``'en:4-ultra-processed-food-and-drink-products'``).

    Returns
    -------
    int | None
        An integer in [1, 4], or ``None`` if the value is missing or
        cannot be parsed.
    """
    # Direct numeric field
    nova_raw = raw.get("nova_group")
    if nova_raw is not None:
        try:
            val = int(nova_raw)
            if 1 <= val <= 4:
                return val
        except (ValueError, TypeError):
            pass

    # Fallback: parse from tags like 'en:4-ultra-processed-…'
    nova_tags = raw.get("nova_groups_tags")
    if nova_tags and isinstance(nova_tags, list):
        for tag in nova_tags:
            if not isinstance(tag, str):
                continue
            # Strip language prefix
            stripped = tag.split(":", 1)[-1] if ":" in tag else tag
            # The first character is typically the group digit
            if stripped and stripped[0].isdigit():
                try:
                    val = int(stripped[0])
                    if 1 <= val <= 4:
                        return val
                except (ValueError, TypeError):
                    pass

    return None
