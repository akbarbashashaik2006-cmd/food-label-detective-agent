"""
Additive detective: find E-numbers / INS numbers in a product and explain them.

Additives are detected from three places:
1. Open Food Facts ``additives_tags`` (e.g. ``en:e322i``)
2. Codes written in the ingredient text: ``E330``, ``INS 621``, ``e-150d``
3. Codes or names inside a function bracket: ``flavour enhancers (627, 631)``,
   ``emulsifier (soy lecithin)``

Each hit is looked up in ``data/additives.json``, a plain-English guide with a
risk level (none / limited / moderate / high) per additive.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADDITIVES_FILE = PROJECT_ROOT / "data" / "additives.json"

RISK_ORDER = {"high": 0, "moderate": 1, "limited": 2, "unknown": 3, "none": 4}
RISK_LABEL = {
    "high": "High risk",
    "moderate": "Moderate risk",
    "limited": "Limited risk",
    "none": "No known risk",
    "unknown": "Not in our guide",
}

_CODE_IN_TEXT = re.compile(
    r"\b(?:e|ins)\s?-?\s?(\d{3,4})\s?([a-f])?(?:\s?\(?(?:i{1,3}|iv|v|vi)\)?)?(?![\w])",
    re.IGNORECASE,
)
_FUNCTION_WORDS = re.compile(
    r"(colou?rs?|preservatives?|emulsifiers?|stabili[sz]ers?|thickeners?|thickening agents?|"
    r"flavou?r enhancers?|acidity regulators?|acidifiers?|antioxidants?|raising agents?|"
    r"leavening agents?|sweeteners?|humectants?|firming agents?|anti-?caking agents?|"
    r"gelling agents?|glazing agents?|improvers?|acids?)\s*[\(\[]",
    re.IGNORECASE,
)
# A 3-4 digit number that is not part of a decimal, percentage or weight ("2.5%", "1000 mg").
_BARE_CODE = re.compile(
    r"(?<!\d)(?<!\d[.,])(\d{3,4})\s?([a-f](?![a-z]))?(?!\d|[.,]\d|\s?%|\s?(?:mg|g|kg|ml|kcal|kj)\b)",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def load_guide() -> dict[str, dict]:
    """The additive guide keyed by normalised code (``E150D``)."""
    try:
        raw = json.loads(ADDITIVES_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k.upper(): v for k, v in raw.items() if not k.startswith("_")}


@lru_cache(maxsize=1)
def _alias_patterns() -> list[tuple[re.Pattern, str]]:
    patterns = []
    for code, info in load_guide().items():
        for alias in info.get("aliases", []):
            patterns.append((re.compile(rf"\b{re.escape(alias.lower())}s?\b"), code))
    # Longest aliases first so "soy lecithin" is matched before "lecithin".
    patterns.sort(key=lambda p: -len(p[0].pattern))
    return patterns


def normalise_code(number: str, letter: str | None = "") -> str | None:
    """'150', 'd' -> 'E150D'. Returns None for numbers outside the E100-E1599 range."""
    try:
        n = int(number)
    except (TypeError, ValueError):
        return None
    if not 100 <= n <= 1599:
        return None
    return f"E{n}{(letter or '').upper()}"


def _resolve(code: str) -> str:
    """Prefer the lettered entry if it exists (E150D), else the base number (E472E -> E472E / E322I -> E322)."""
    guide = load_guide()
    if code in guide:
        return code
    base = re.sub(r"[A-Z]+$", "", code)
    return base if base in guide else code


def _bracket_contents(text: str, start: int) -> str:
    """Return the text inside the bracket that opens at ``start`` (handles nesting)."""
    depth, out = 0, []
    for ch in text[start:start + 200]:
        if ch in "([":
            depth += 1
            if depth == 1:
                continue
        elif ch in ")]":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
    return "".join(out)


def detect_codes(ingredients_text: str = "", tags: Iterable[str] = ()) -> list[str]:
    """All additive codes found, normalised and de-duplicated, in order of discovery."""
    found: list[str] = []

    def add(code: str | None) -> None:
        if code:
            code = _resolve(code)
            if code not in found:
                found.append(code)

    for tag in tags or []:
        m = re.match(r"(?:[a-z]{2}:)?e(\d{3,4})([a-f])?", str(tag).strip().lower())
        if m:
            add(normalise_code(m.group(1), m.group(2)))

    text = ingredients_text or ""
    lower = text.lower()
    for m in _CODE_IN_TEXT.finditer(text):
        add(normalise_code(m.group(1), m.group(2)))

    for m in _FUNCTION_WORDS.finditer(text):
        inside = _bracket_contents(text, m.end() - 1)
        for num in _BARE_CODE.finditer(inside):
            add(normalise_code(num.group(1), num.group(2)))

    for pattern, code in _alias_patterns():
        if pattern.search(lower):
            add(code)

    return found


def describe(code: str) -> dict:
    """Guide entry for one code, with safe defaults for codes not in the guide."""
    info = load_guide().get(code.upper())
    if not info:
        return {
            "code": code.upper(), "name": "Additive", "function": "Additive",
            "risk": "unknown", "note": "Not in our additive guide yet.", "vegan": True,
        }
    return {
        "code": code.upper(),
        "name": info.get("name", code),
        "function": info.get("function", "Additive"),
        "risk": info.get("risk", "unknown"),
        "note": info.get("note", ""),
        "vegan": info.get("vegan", True),
    }


def analyse_additives(ingredients_text: str = "", tags: Iterable[str] = ()) -> list[dict]:
    """Detected additives with explanations, most concerning first."""
    items = [describe(c) for c in detect_codes(ingredients_text, tags)]
    items.sort(key=lambda a: (RISK_ORDER.get(a["risk"], 9), a["code"]))
    return items


def risk_counts(additives: list[dict]) -> dict[str, int]:
    counts = {k: 0 for k in RISK_ORDER}
    for a in additives:
        counts[a["risk"]] = counts.get(a["risk"], 0) + 1
    return counts
