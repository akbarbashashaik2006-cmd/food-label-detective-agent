"""
Utility helpers for the Food Label Detective Agent.

Pure functions with no side-effects — safe to call from anywhere.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional


# ─────────────────────────────────────────────
#  Barcode validation
# ─────────────────────────────────────────────

def validate_barcode(code: str) -> bool:
    """
    Validate an EAN-13, UPC-A, or EAN-8 barcode using the standard
    check-digit algorithm.

    Returns True if the barcode is structurally valid.
    """
    code = code.strip()
    if not code.isdigit():
        return False
    if len(code) == 12:
        code = "0" + code
    if len(code) not in (8, 13):
        return False

    digits = [int(d) for d in code]
    check = digits[-1]

    weights = [3 if idx % 2 == 0 else 1 for idx in range(len(digits) - 1)]
    total = sum(d * w for d, w in zip(reversed(digits[:-1]), weights))
    expected = (10 - (total % 10)) % 10
    return expected == check


def normalize_barcode(code: str) -> str:
    """
    Normalize a barcode string: strip whitespace, pad UPC-A (12 digits)
    to EAN-13 (13 digits) by prepending a zero.
    """
    code = code.strip()
    if len(code) == 12 and code.isdigit():
        code = "0" + code
    return code


# ─────────────────────────────────────────────
#  Text normalization
# ─────────────────────────────────────────────

def normalize_text(text: str) -> str:
    """
    Normalize ingredient / label text:
    - Unicode NFKD normalization
    - Lowercase
    - Collapse whitespace
    - Strip leading/trailing whitespace
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def parse_ingredients_text(text: str) -> list[str]:
    """
    Split a raw ingredients string into individual ingredient names.

    Handles comma-separated, semicolon-separated, and parenthetical
    sub-ingredients.  Returns a flat list of trimmed, lowercased names.
    """
    if not text:
        return []

    # Remove percentage indicators like "13%" / "7,4 %" and OFF's _allergen_ markers
    text = re.sub(r"\d+([.,]\d+)?\s*%", "", text)
    text = text.replace("_", "")
    # Drop brackets left empty by the percentage removal: "hazelnuts (13%)" -> "hazelnuts"
    text = re.sub(r"[\(\[]\s*[\)\]]", "", text)
    # Replace semicolons with commas for uniform splitting
    text = text.replace(";", ",")
    # Remove parenthetical sub-ingredients but keep outer ingredient
    # e.g. "emulsifier (soy lecithin)" → "emulsifier, soy lecithin"
    text = re.sub(r"\(([^)]+)\)", r", \1", text)
    # Remove brackets
    text = re.sub(r"[\[\]]", "", text)

    parts = text.split(",")
    ingredients = []
    for part in parts:
        cleaned = normalize_text(part.strip(" .\t\n"))
        if cleaned and len(cleaned) > 1:
            ingredients.append(cleaned)
    return ingredients


def clean_tag(tag: str) -> str:
    """
    Clean an OFF tag like 'en:milk' → 'milk'.
    Strips the language prefix and normalizes.
    """
    if ":" in tag:
        tag = tag.split(":", 1)[1]
    return tag.replace("-", " ").strip().lower()


def clean_tags(tags: list) -> list[str]:
    """Clean a list of OFF tags."""
    if not tags:
        return []
    return [clean_tag(t) for t in tags if isinstance(t, str) and t.strip()]


# ─────────────────────────────────────────────
#  Nutrient helpers
# ─────────────────────────────────────────────

_NUTRIENT_KEYS = [
    "energy-kcal_100g",
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "salt_100g",
    "sodium_100g",
]


def extract_nutriments(raw_nutriments: dict) -> dict[str, float]:
    """
    Extract the key nutrient values from OFF's verbose nutriments dict.

    Returns a dict with simplified keys like 'sugar_100g', 'fat_100g', etc.
    Missing values are omitted (not set to 0).
    """
    if not raw_nutriments:
        return {}

    result: dict[str, float] = {}
    key_map = {
        "energy-kcal_100g": "energy_kcal_100g",
        "fat_100g": "fat_100g",
        "saturated-fat_100g": "saturated_fat_100g",
        "carbohydrates_100g": "carbohydrates_100g",
        "sugars_100g": "sugar_100g",
        "fiber_100g": "fiber_100g",
        "proteins_100g": "protein_100g",
        "salt_100g": "salt_100g",
        "sodium_100g": "sodium_100g",
    }

    for off_key, our_key in key_map.items():
        value = raw_nutriments.get(off_key)
        if value is not None:
            try:
                result[our_key] = round(float(value), 2)
            except (ValueError, TypeError):
                pass
    return result


# ─────────────────────────────────────────────
#  Claim extraction
# ─────────────────────────────────────────────

_CLAIM_PATTERNS = [
    r"sugar[\s-]*free",
    r"no[\s-]*sugar",
    r"zero[\s-]*sugar",
    r"low[\s-]*sugar",
    r"no[\s-]*preservative",
    r"preservative[\s-]*free",
    r"no[\s-]*artificial",
    r"all[\s-]*natural",
    r"100%?\s*natural",
    r"\bnatural\b",
    r"\borganic\b",
    r"\bvegan\b",
    r"\bvegetarian\b",
    r"no[\s-]*palm[\s-]*oil",
    r"low[\s-]*fat",
    r"fat[\s-]*free",
    r"low[\s-]*sodium",
    r"low[\s-]*salt",
    r"no[\s-]*added[\s-]*salt",
    r"whole[\s-]*grain",
    r"high[\s-]*protein",
    r"high[\s-]*fiber",
    r"gluten[\s-]*free",
    r"lactose[\s-]*free",
    r"no[\s-]*cholesterol",
    r"light\b",
    r"\blite\b",
    r"diet\b",
    r"no[\s-]*msg",
    r"no[\s-]*transfat",
    r"trans[\s-]*fat[\s-]*free",
]

_COMPILED_CLAIM_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _CLAIM_PATTERNS]


def extract_claims(product_name: str, labels: list[str]) -> list[str]:
    """
    Extract front-of-pack health/diet claims from the product name
    and label tags.  Returns de-duplicated, lowercased claim strings.
    """
    claims: set[str] = set()
    combined_text = f"{product_name} {' '.join(labels)}".lower()

    for pattern in _COMPILED_CLAIM_PATTERNS:
        match = pattern.search(combined_text)
        if match:
            claims.add(normalize_text(match.group()))

    return sorted(claims)


# ─────────────────────────────────────────────
#  Data completeness scoring
# ─────────────────────────────────────────────

def compute_completeness(product_dict: dict) -> float:
    """
    Score how complete a product's data is (0–1).

    Checks presence of: name, brand, ingredients_text, at least 3 nutrient
    values, nutriscore, nova_group, allergens info, and image.
    """
    checks = [
        bool(product_dict.get("product_name") or product_dict.get("product_name_en")),
        bool(product_dict.get("brands")),
        bool(product_dict.get("ingredients_text") or product_dict.get("ingredients_text_en")),
        len([k for k in (product_dict.get("nutriments") or {}) if k.endswith("_100g")]) >= 3,
        product_dict.get("nutriscore_grade") is not None or product_dict.get("nutrition_grades") is not None,
        product_dict.get("nova_group") is not None,
        bool(product_dict.get("allergens_tags")),
        bool(product_dict.get("image_front_url") or product_dict.get("image_url")),
    ]
    return round(sum(checks) / len(checks), 2)


# ─────────────────────────────────────────────
#  JSON helpers
# ─────────────────────────────────────────────

def safe_json_loads(text: str, default: Optional[dict] = None) -> dict:
    """Parse JSON string, returning *default* on any error."""
    import json

    if not text:
        return default or {}
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default or {}


def truncate(text: str, max_len: int = 500) -> str:
    """Truncate text with ellipsis if it exceeds *max_len*."""
    if not text:
        return ""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."
