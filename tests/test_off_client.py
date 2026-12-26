"""
Unit tests for OFFClient and barcode validation helpers.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.off_client import OFFClient, _csv_row_to_off_dict
from src.utils import normalize_barcode, validate_barcode


def test_normalize_barcode():
    assert normalize_barcode("123456789012") == "0123456789012"
    assert normalize_barcode("8901058858280") == "8901058858280"
    assert normalize_barcode(" 3017620422003 ") == "3017620422003"


def test_validate_barcode():
    assert validate_barcode("8901058858280") is True
    assert validate_barcode("3017620422003") is True
    assert validate_barcode("abc") is False
    assert validate_barcode("1234") is False


def test_csv_row_to_off_dict():
    row = {
        "barcode": "8901058858280",
        "name": "Maggi Noodles",
        "brand": "Nestle",
        "ingredients": "wheat flour, palm oil, salt",
        "sugar_100g": "2.5",
        "fat_100g": "15.0",
        "salt_100g": "3.2",
        "nova_group": "4",
        "nutriscore": "d",
        "allergens": "wheat,milk",
        "labels": "high-fiber",
        "image_url": "https://example.test/maggi.png",
    }
    d = _csv_row_to_off_dict(row)
    assert d["code"] == "8901058858280"
    assert d["product_name"] == "Maggi Noodles"
    assert d["brands"] == "Nestle"
    assert d["nutriments"]["sugars_100g"] == 2.5
    assert d["nova_group"] == 4
    assert d["nutriscore_grade"] == "d"
    assert "en:wheat" in d["allergens_tags"]
    assert d["image_url"] == "https://example.test/maggi.png"
    assert d["image_front_url"] == "https://example.test/maggi.png"


def test_off_client_csv_fallback():
    client = OFFClient()
    res = client.get_from_csv(code="8901058858280")
    assert res is not None
    assert res["product_name"] == "Maggi 2-Minute Noodles Masala"


def test_off_client_csv_fallback_name_hint():
    client = OFFClient()
    res = client.get_from_csv(name_hint="Nutella")
    assert res is not None
    assert "Nutella" in res["product_name"]
    assert res["image_url"]


def test_get_with_fallback_name_prefers_local_catalog(monkeypatch):
    client = OFFClient()
    api_search = MagicMock(return_value=[
        {"code": "0000000000000", "product_name": "Maggi unrelated API result"}
    ])
    monkeypatch.setattr(client, "search_by_name", api_search)

    res, source = client.get_with_fallback(name_hint="Maggi")

    assert res is not None
    assert source == "local_csv"
    assert res["code"] == "8901058858280"
    assert res["image_url"]
    api_search.assert_not_called()


def test_get_with_fallback_csv():
    client = OFFClient()
    res, source = client.get_with_fallback(code="8901058858280")
    assert res is not None
    assert source in ["api_barcode", "local_csv"]
