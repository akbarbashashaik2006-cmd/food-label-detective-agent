"""Health score: deterministic, explainable, and in line with the risk verdicts."""

from src.health_score import band, compute_health_score, looks_like_drink
from src.models import ProductData


def make(**kw) -> ProductData:
    base = dict(name="Test product", ingredients_text="wheat flour, water, salt")
    base.update(kw)
    return ProductData(**base)


def test_chocolate_spread_scores_poor():
    p = make(
        name="Hazelnut spread",
        nutriments={"sugar_100g": 56.3, "fat_100g": 30.9, "saturated_fat_100g": 10.6,
                    "salt_100g": 0.1, "energy_kcal_100g": 539, "protein_100g": 6.3},
        nova_group=4, ingredients_text="sugar, palm oil, hazelnuts, cocoa, skimmed milk powder, lecithins (soy)",
    )
    hs = compute_health_score(p)
    assert hs.score is not None and hs.score < 35
    assert hs.label == "Poor"
    labels = [i.label for i in hs.negatives]
    assert labels[0] == "Sugar"  # biggest deduction first
    assert "Palm oil" in labels and "Ultra-processed" in labels


def test_plain_milk_scores_excellent_and_is_not_a_drink():
    p = make(name="Toned milk", nutriments={"sugar_100g": 4.7, "fat_100g": 3.0,
                                            "saturated_fat_100g": 1.9, "salt_100g": 0.1},
             nova_group=1, ingredients_text="toned milk")
    assert not looks_like_drink(p)
    hs = compute_health_score(p)
    assert hs.score >= 80 and hs.label == "Excellent"


def test_sugary_drink_penalised_more_than_juice():
    cola = make(name="Cola soft drink", nutriments={"sugar_100g": 10.6, "fat_100g": 0, "salt_100g": 0},
                nova_group=4, ingredients_text="carbonated water, sugar, colour (caramel e150d), phosphoric acid")
    juice = make(name="Orange juice", nutriments={"sugar_100g": 8.9, "fat_100g": 0, "salt_100g": 0},
                 nova_group=1, ingredients_text="orange juice")
    hs_cola, hs_juice = compute_health_score(cola), compute_health_score(juice)
    assert hs_cola.is_drink and hs_juice.is_drink
    assert any(i.label == "Sugary drink" for i in hs_cola.items)
    assert not any(i.label == "Sugary drink" for i in hs_juice.items)
    assert hs_cola.score < 40 < hs_juice.score


def test_nutriscore_fallback_and_unrated():
    only_grade = make(nutriscore="b", nova_group=3)
    hs = compute_health_score(only_grade)
    assert hs.basis == "nutriscore" and 60 <= hs.score <= 80
    nothing = make(ingredients_text="")
    hs = compute_health_score(nothing)
    assert hs.score is None and hs.label == "Not rated"


def test_fibre_and_protein_bonus_and_bounds():
    oats = make(name="Rolled oats", nutriments={"sugar_100g": 1, "fat_100g": 7, "saturated_fat_100g": 1.2,
                                                 "salt_100g": 0.01, "fiber_100g": 10, "protein_100g": 13},
                nova_group=1, ingredients_text="whole grain oats")
    hs = compute_health_score(oats)
    assert hs.score == 100  # capped
    assert {i.label for i in hs.positives} == {"Fibre", "Protein"}


def test_bands():
    assert band(None)[0] == "Not rated"
    assert band(100)[0] == "Excellent"
    assert band(60)[0] == "Good"
    assert band(35)[0] == "Mediocre"
    assert band(0)[0] == "Poor"
