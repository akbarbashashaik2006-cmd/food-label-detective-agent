"""
Health score: one transparent 0-100 number per product.

The score starts at 100 and every deduction or bonus is itemised, so the app
can show exactly *why* a product scored what it did:

- Nutrition (per 100 g / 100 ml) using UK FSA traffic-light thresholds, with
  the stricter drink thresholds for beverages: sugar, salt, saturated fat,
  fat and energy are penalised; fibre and protein earn a bonus.
- Processing: NOVA 4 (ultra-processed) and NOVA 3 cost points.
- Additives: each additive is penalised by its risk level in the guide.
- Palm oil costs a few points.

When no nutrition values are on file the Nutri-Score grade stands in for the
nutrition part. With neither, the score is ``None`` (not enough evidence).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.additives import analyse_additives
from src.models import ProductData

BANDS = [  # (min score, label, colour)
    (80, "Excellent", "#2F7A4F"),
    (60, "Good", "#8DB33A"),
    (35, "Mediocre", "#EE8100"),
    (0, "Poor", "#E5482F"),
]

# (key, label, unit, (medium, high, very-high) for food, same for drinks, points for each level)
_NEGATIVES = [
    ("sugar_100g", "Sugar", "g", (5.0, 12.5, 22.5), (2.5, 5.0, 8.0), (6, 16, 30)),
    ("salt_100g", "Salt", "g", (0.3, 0.75, 1.5), (0.3, 0.5, 0.75), (4, 12, 25)),
    ("saturated_fat_100g", "Saturated fat", "g", (1.5, 2.5, 5.0), (0.75, 1.5, 2.5), (3, 8, 15)),
    ("fat_100g", "Fat", "g", (3.0, 10.0, 17.5), (1.5, 5.0, 8.75), (0, 4, 8)),
    ("energy_kcal_100g", "Energy", "kcal", (250.0, 350.0, 500.0), (30.0, 50.0, 80.0), (0, 4, 8)),
]
_ADDITIVE_PENALTY = {"high": 12, "moderate": 5, "limited": 1, "unknown": 1, "none": 0}
_ADDITIVE_CAP = 30
_NUTRISCORE_BASE = {"a": 92, "b": 76, "c": 56, "d": 36, "e": 18}

_DRINK_HINTS = re.compile(
    r"\b(drink|beverage|juice|soda|cola|lemonade|nectar|smoothie|lassi|milkshake|"
    r"iced tea|energy drink|squash|sharbat|sherbet|aamras|coconut water)\b",
    re.IGNORECASE,
)
_ADDED_SUGAR = re.compile(
    r"sugar|syrup|glucose|fructose|dextrose|sucrose|invert|jaggery|az[uú]car|sucre|zucker|"
    r"a[cç][uú]car|zucchero|suiker|cukier|sirop|jarabe",
    re.IGNORECASE,
)
_PALM = re.compile(r"palm\s*(?:oil|olein|fat|kernel|stearin)|palmolein", re.IGNORECASE)


@dataclass
class ScoreItem:
    label: str            # "Sugar"
    detail: str           # "56.3 g per 100 g, very high"
    points: int           # negative = deduction, positive = bonus
    kind: str = "nutrition"  # nutrition | processing | additives | ingredients

    def to_dict(self) -> dict:
        return {"label": self.label, "detail": self.detail, "points": self.points, "kind": self.kind}


@dataclass
class HealthScore:
    score: int | None
    label: str
    color: str
    is_drink: bool = False
    basis: str = "nutrition"  # nutrition | nutriscore | none
    items: list[ScoreItem] = field(default_factory=list)
    additives: list[dict] = field(default_factory=list)

    @property
    def negatives(self) -> list[ScoreItem]:
        return sorted((i for i in self.items if i.points < 0), key=lambda i: i.points)

    @property
    def positives(self) -> list[ScoreItem]:
        return sorted((i for i in self.items if i.points > 0), key=lambda i: -i.points)

    def to_dict(self) -> dict:
        return {
            "score": self.score, "label": self.label, "color": self.color,
            "is_drink": self.is_drink, "basis": self.basis,
            "items": [i.to_dict() for i in self.items],
        }


def band(score: int | None) -> tuple[str, str]:
    if score is None:
        return "Not rated", "#A8957F"
    for minimum, label, color in BANDS:
        if score >= minimum:
            return label, color
    return BANDS[-1][1], BANDS[-1][2]


def looks_like_drink(product: ProductData) -> bool:
    # Plain milk is scored with food thresholds: its sugar is natural lactose.
    cats = " ".join(product.categories or []).lower()
    if any(w in cats for w in ("beverage", "drink", "juice", "soda")):
        return "dairies" not in cats or "milkshake" in cats
    return bool(_DRINK_HINTS.search(product.name or ""))


def _fmt(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def compute_health_score(product: ProductData) -> HealthScore:
    nutr = product.nutriments or {}
    drink = looks_like_drink(product)
    per = "100 ml" if drink else "100 g"
    items: list[ScoreItem] = []

    has_nutrition = sum(1 for k in ("sugar_100g", "salt_100g", "fat_100g", "saturated_fat_100g") if k in nutr) >= 2
    grade = (product.nutriscore or "").lower()

    if has_nutrition:
        basis, score = "nutrition", 100
        for key, label, unit, food_t, drink_t, pts in _NEGATIVES:
            if key not in nutr:
                continue
            value = float(nutr[key])
            medium, high, very_high = drink_t if drink else food_t
            if value > very_high:
                level, lost = "very high", pts[2]
            elif value > high:
                level, lost = "high", pts[1]
            elif value > medium:
                level, lost = "moderate", pts[0]
            else:
                level, lost = "low", 0
            if lost:
                items.append(ScoreItem(label, f"{_fmt(value)} {unit} per {per}, {level}", -lost))
            elif key in ("sugar_100g", "salt_100g", "saturated_fat_100g"):
                items.append(ScoreItem(label, f"{_fmt(value)} {unit} per {per}, low", 0))
        fiber = float(nutr.get("fiber_100g", 0) or 0)
        if fiber >= 6:
            items.append(ScoreItem("Fibre", f"{_fmt(fiber)} g per {per}, high in fibre", 6))
        elif fiber >= 3:
            items.append(ScoreItem("Fibre", f"{_fmt(fiber)} g per {per}, source of fibre", 3))
        sugar = float(nutr.get("sugar_100g", 0) or 0)
        if drink and sugar > 2.5 and _ADDED_SUGAR.search(product.ingredients_text or ""):
            items.append(ScoreItem("Sugary drink", "Sugar is added to a drink, the easiest calories to over-consume", -15))
        protein = float(nutr.get("protein_100g", 0) or 0)
        if protein >= 12:
            items.append(ScoreItem("Protein", f"{_fmt(protein)} g per {per}, high in protein", 5))
        elif protein >= 6:
            items.append(ScoreItem("Protein", f"{_fmt(protein)} g per {per}, source of protein", 2))
    elif grade in _NUTRISCORE_BASE:
        basis, score = "nutriscore", 100
        lost = 100 - _NUTRISCORE_BASE[grade]
        items.append(ScoreItem("Nutri-Score", f"Grade {grade.upper()} (detailed nutrients not on file)", -lost))
    else:
        additives = analyse_additives(product.ingredients_text, _additive_tags(product))
        return HealthScore(None, "Not rated", "#A8957F", drink, "none", [], additives)

    # Processing
    if product.nova_group == 4:
        items.append(ScoreItem("Ultra-processed", "NOVA group 4", -20, "processing"))
    elif product.nova_group == 3:
        items.append(ScoreItem("Processed", "NOVA group 3", -5, "processing"))
    elif product.nova_group == 1:
        items.append(ScoreItem("Minimally processed", "NOVA group 1", 0, "processing"))

    # Additives
    additives = analyse_additives(product.ingredients_text, _additive_tags(product))
    penalty = min(_ADDITIVE_CAP, sum(_ADDITIVE_PENALTY.get(a["risk"], 0) for a in additives))
    risky = [a for a in additives if a["risk"] in ("high", "moderate")]
    if penalty:
        names = ", ".join(f'{a["code"]} {a["name"]}' for a in risky[:3]) or f"{len(additives)} low-concern additives"
        items.append(ScoreItem("Additives", names, -penalty, "additives"))
    elif product.ingredients_text and not additives:
        items.append(ScoreItem("No additives", "None detected in the ingredient list", 0, "additives"))

    # Palm oil
    if _PALM.search(product.ingredients_text or "") or any(
        t in ("palm-oil", "palm oil") for t in product.ingredients_analysis_tags or []
    ):
        items.append(ScoreItem("Palm oil", "Listed in the ingredients", -3, "ingredients"))

    total = score + sum(i.points for i in items)
    total = int(max(0, min(100, round(total))))
    label, color = band(total)
    return HealthScore(total, label, color, drink, basis, items, additives)


def _additive_tags(product: ProductData) -> list[str]:
    return list(getattr(product, "additives", []) or [])
