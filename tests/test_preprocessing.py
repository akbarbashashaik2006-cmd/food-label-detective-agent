"""
Unit tests for preprocessing.normalize_product and utility helpers.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import ProductData
from src.preprocessing import normalize_product
from src.utils import clean_tags, extract_claims, parse_ingredients_text


def test_normalize_product_complete():
    raw = {
        "code": "3017620422003",
        "product_name": "Nutella",
        "brands": "Ferrero",
        "categories_tags": ["en:spreads", "en:hazelnut-spreads"],
        "ingredients_text": "Sugar, palm oil, hazelnuts 13%, skimmed milk powder",
        "nutriments": {
            "sugars_100g": 56.3,
            "fat_100g": 30.9,
            "salt_100g": 0.107,
        },
        "nutriscore_grade": "e",
        "nova_group": 4,
        "allergens_tags": ["en:milk", "en:nuts"],
        "labels_tags": ["en:no-preservatives"],
    }
    prod = normalize_product(raw, data_source="openfoodfacts")
    assert prod.barcode == "3017620422003"
    assert prod.name.lower() == "nutella"
    assert prod.brand == "Ferrero"
    assert "spreads" in prod.categories
    assert prod.nutriscore == "e"
    assert prod.nova_group == 4
    assert "milk" in prod.allergens
    assert prod.data_completeness > 0.5


def test_normalize_product_empty():
    prod = normalize_product({})
    assert prod.name.lower() == "unknown product"
    assert prod.data_completeness == 0.0


def test_parse_ingredients_text():
    text = "wheat flour, palm oil, salt (1%), sugar; turmeric"
    parsed = parse_ingredients_text(text)
    assert "wheat flour" in parsed
    assert "palm oil" in parsed
    assert "turmeric" in parsed


def test_clean_tags():
    tags = ["en:milk", "en:palm-oil", "fr:sucre"]
    cleaned = clean_tags(tags)
    assert cleaned == ["milk", "palm oil", "sucre"]


def test_extract_claims():
    claims = extract_claims("Sugar Free Cookie", ["en:no-preservatives"])
    assert "sugar free" in claims
    assert len(claims) >= 1
