"""Healthier swaps (network mocked) and the downloadable report."""

import src.alternatives as alt
from src.health_score import compute_health_score
from src.models import AnalysisResult, PipelineResult, ProductData
from src.report import build_report_html


def _hit(code, name, sugar, nova=3, brand="xx:Good Co", fat=8, sat=1, salt=0.2):
    return {
        "code": code, "product_name": name, "brands": [brand], "nova_group": nova,
        "nutrition_grades": "b", "categories": ["en:biscuits"],
        "nutriments": {"sugars_100g": sugar, "fat_100g": fat, "salt_100g": salt, "saturated-fat_100g": sat},
        "ingredients_text": "whole wheat flour, oats, sugar, sunflower oil",
    }


def test_category_guess_prefers_name_map_then_english_tags():
    assert alt.guess_category(ProductData(name="Maggi 2-Minute Noodles")) == "en:instant-noodles"
    assert alt.guess_category(ProductData(name="Coca-Cola Original", categories=["en:bebidas-cafeína"])) == "en:sodas"
    assert alt.guess_category(ProductData(name="Mystery", categories=["en:snacks", "en:rice-cakes"])) == "en:rice-cakes"
    assert alt.guess_category(ProductData(name="Mystery")) is None


def test_find_swaps_keeps_only_clearly_better_products(monkeypatch):
    product = ProductData(
        name="Sweet biscuits", barcode="8900000000001", nova_group=4,
        nutriments={"sugar_100g": 27, "fat_100g": 14, "salt_100g": 0.7, "saturated_fat_100g": 6},
        ingredients_text="wheat flour, sugar, palm oil",
    )
    score = compute_health_score(product).score
    hits = [
        _hit("1", "Oat Digestive", 9),
        _hit("2", "Oat Digestive Big Pack", 9),        # same product family: de-duplicated
        _hit("3", "Sugar Bomb", 40, nova=4, fat=25, sat=12, salt=1.6),  # not better: dropped
        _hit("4", "Кекс", 5),                          # not readable in English: dropped
        _hit("5", "Rye Crispbread", 2),
    ]
    monkeypatch.setattr(alt, "_search", lambda q, **kw: hits)
    monkeypatch.setattr(alt, "_image_for", lambda code: "")
    res = alt.find_swaps(product, score)
    names = [s["name"] for s in res["swaps"]]
    assert names == ["Oat Digestive", "Rye Crispbread"]
    assert all(s["score"] >= score + alt.MIN_GAIN for s in res["swaps"])
    assert res["swaps"][0]["brand"] == "Good Co"
    assert any("less sugar" in w for w in res["swaps"][0]["why"])


def test_find_swaps_survives_network_failure(monkeypatch):
    monkeypatch.setattr(alt, "_search", lambda q, **kw: [])
    res = alt.find_swaps(ProductData(name="Instant noodles"), 40)
    assert res["swaps"] == [] and res["searched"] is True


def test_report_is_self_contained_and_escaped():
    product = ProductData(
        name="<script>alert(1)</script> Cookies", brand="Acme", barcode="123",
        nutriments={"sugar_100g": 30, "fat_100g": 20, "salt_100g": 1.0},
        nova_group=4, ingredients_text="sugar, flour, E211",
    )
    result = PipelineResult(
        product=product,
        analysis=AnalysisResult(summary="Very sweet.", flags=["high_sugar"], risk_level="high"),
        health=compute_health_score(product), success=True,
    )
    html = build_report_html(result, swaps=[{"name": "Oat bar", "brand": "B", "score": 80,
                                             "color": "#2F7A4F", "why": ["70% less sugar"]}])
    assert html.startswith("<!DOCTYPE html>")
    assert "<script>alert(1)</script>" not in html
    assert "Why it scored" in html and "E211" in html and "Oat bar" in html
