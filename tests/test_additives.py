"""Additive detection across the ways labels write them."""

from src.additives import analyse_additives, detect_codes, load_guide, risk_counts


def test_guide_loads_and_is_well_formed():
    guide = load_guide()
    assert len(guide) > 80
    for code, info in guide.items():
        assert code.startswith("E")
        assert info["risk"] in {"none", "limited", "moderate", "high"}
        assert info["name"] and info["note"]


def test_e_numbers_ins_numbers_and_lettered_codes():
    text = "sugar, colour (E150d), acidity regulator INS 330, preservative e-211, E322i"
    assert detect_codes(text) == ["E150D", "E330", "E211", "E322"]


def test_numbers_inside_function_brackets():
    text = "spices, flavour enhancers (627, 631), raising agents [503(ii), 500(ii)], salt (2.5%)"
    codes = detect_codes(text)
    assert codes == ["E627", "E631", "E503", "E500"]


def test_names_are_recognised():
    codes = detect_codes("water, sugar, emulsifier (soy lecithin), sweetener: aspartame, monosodium glutamate")
    assert {"E322", "E951", "E621"} <= set(codes)


def test_open_food_facts_tags_and_no_false_positives():
    assert detect_codes("", ["en:e330", "en:e322i"]) == ["E330", "E322"]
    # Weights, percentages and years are not additives
    assert detect_codes("wheat flour 1000 mg, cocoa 25.5%, since 1998, energy 539 kcal") == []


def test_analysis_is_sorted_by_concern():
    adds = analyse_additives("titanium dioxide, citric acid, sodium benzoate")
    assert [a["code"] for a in adds] == ["E171", "E211", "E330"]
    assert adds[0]["risk"] == "high"
    counts = risk_counts(adds)
    assert counts["high"] == 1 and counts["moderate"] == 1 and counts["none"] == 1


def test_non_vegan_additives_are_marked():
    adds = analyse_additives("colour (carmine), glazing agent (shellac)")
    assert all(a["vegan"] is False for a in adds)
