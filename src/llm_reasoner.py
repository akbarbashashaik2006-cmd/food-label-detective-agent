"""
LLM reasoning engine for the Food Label Detective Agent.

Uses Ollama with structured JSON output to analyse food products.
Falls back to a deterministic rule-based engine when Ollama is
unavailable or both model calls fail — the module **never** crashes
and always returns a valid ``AnalysisResult``.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Optional

try:
    import ollama  # type: ignore[import-untyped]
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

from src.models import ProductData, AnalysisResult


# ─────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────

DEFAULT_MODEL: str = "llama3.1:8b"
FALLBACK_MODEL: str = "qwen2.5:7b"

ANALYSIS_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "flags": {"type": "array", "items": {"type": "string"}},
        "risk_level": {
            "type": "string",
            "enum": ["low", "medium", "high", "unknown"],
        },
        "contradictions": {"type": "array", "items": {"type": "string"}},
        "preference_violations": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
        "recommendations": {"type": "array", "items": {"type": "string"}},
        "disclaimer": {"type": "string"},
    },
    "required": [
        "summary",
        "flags",
        "risk_level",
        "contradictions",
        "confidence",
        "recommendations",
    ],
}

_DISCLAIMER: str = (
    "⚠️ Not medical advice — verify allergy information "
    "with the product packaging and manufacturer."
)

# Common preservative E-numbers (E200–E299) and named preservatives
_PRESERVATIVE_E_PATTERN: re.Pattern[str] = re.compile(
    r"\be2\d{2}[a-z]?\b", re.IGNORECASE
)
_NAMED_PRESERVATIVES: list[str] = [
    "sodium benzoate",
    "potassium sorbate",
    "sorbic acid",
    "benzoic acid",
    "sodium nitrite",
    "sodium nitrate",
    "calcium propionate",
    "sodium metabisulfite",
    "sulfur dioxide",
    "sodium sulfite",
    "potassium metabisulfite",
    "sodium bisulfite",
    "bha",
    "bht",
    "tbhq",
]

# Known artificial-sounding additives (broad heuristic for "natural" claim checks)
_ARTIFICIAL_MARKERS: list[str] = [
    "artificial",
    "modified starch",
    "monosodium glutamate",
    "aspartame",
    "acesulfame",
    "sucralose",
    "saccharin",
    "carboxymethyl",
    "polysorbate",
    "sodium stearoyl",
    "dimethylpolysiloxane",
]

_SYSTEM_PROMPT: str = (
    "You are a food safety and nutrition expert AI. Analyze the following "
    "food product data and provide a structured assessment. Be factual, "
    "cite specific ingredients and nutrient values. Flag any health concerns, "
    "allergens, ultra-processing markers, or misleading claims. If data is "
    "incomplete, note it and lower your confidence score."
)


def _has_palm_tag(tags: list[str]) -> bool:
    """True only for OFF's positive palm-oil tag, not 'palm oil free' / 'content unknown'."""
    return any(t.replace("-", " ").strip() in ("palm oil", "en:palm oil") for t in tags)


_DRINK_WORDS = re.compile(
    r"\b(cola|soda|soft drink|juice|nectar|lemonade|iced tea|energy drink|squash|aamras|smoothie|beverage)s?\b",
    re.IGNORECASE,
)


def _looks_like_drink(product: ProductData) -> bool:
    """Sweetened drinks are judged per 100 ml; plain milk and water are excluded."""
    cats = " ".join(product.categories).lower()
    if any(w in cats for w in ("milks", "dairy", "waters")):
        return False
    return bool(_DRINK_WORDS.search(product.name or "")) or any(
        w in cats for w in ("beverages", "sodas", "juices", "soft drinks", "sweetened beverages")
    )


def _join_words(items: list[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


# ─────────────────────────────────────────────
#  LLMReasoner
# ─────────────────────────────────────────────

class LLMReasoner:
    """Analyse food products with an LLM or a rule-based fallback."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        fallback_model: str = FALLBACK_MODEL,
    ) -> None:
        self.model: str = os.getenv("OLLAMA_MODEL") or model
        self.fallback_model: str = fallback_model
        # Which engine produced the most recent result ("rule-based" or a model name).
        self.last_engine: str = "rule-based"
        self._rag = None
        self._rag_failed = False
        self._models_cache: tuple[float, list[str]] = (0.0, [])

    def available_models(self) -> list[str]:
        """Models installed in the local Ollama server (cached 60 s; [] if offline)."""
        if not OLLAMA_AVAILABLE:
            return []
        stamp, cached = self._models_cache
        if time.time() - stamp < 60:
            return cached
        names: list[str] = []
        try:
            resp = ollama.list()
            items = getattr(resp, "models", None)
            if items is None and isinstance(resp, dict):
                items = resp.get("models", [])
            for item in items or []:
                name = getattr(item, "model", None) or (item.get("model") or item.get("name") if isinstance(item, dict) else None)
                if name:
                    names.append(str(name))
        except Exception:  # noqa: BLE001 - server not running
            names = []
        self._models_cache = (time.time(), names)
        return names

    def models_to_try(self) -> list[str]:
        """Preferred models that are installed; otherwise the first installed model."""
        installed = self.available_models()
        if not installed:
            return []

        def matches(wanted: str) -> Optional[str]:
            for name in installed:
                if name == wanted or name.split(":")[0] == wanted:
                    return name
            return None

        preferred = [m for m in (matches(self.model), matches(self.fallback_model)) if m]
        return preferred or installed[:1]

    def _guidance_for(self, product: ProductData) -> list[str]:
        """Fetch relevant FSSAI / WHO guidance snippets to ground the prompt."""
        if self._rag_failed:
            return []
        try:
            if self._rag is None:
                from src.rag_store import NutritionRAGStore
                self._rag = NutritionRAGStore()
            query_terms = ["sugar", "salt", "sodium", "processed", "fat"]
            if product.nova_group == 4:
                query_terms.append("ultra-processed NOVA")
            return self._rag.retrieve_guidance(" ".join(query_terms), n_results=3)
        except Exception:  # noqa: BLE001 - grounding is optional
            self._rag_failed = True
            return []

    # ── public API ────────────────────────────

    def analyze(
        self,
        product: ProductData,
        user_preferences: Optional[dict] = None,
        use_llm: bool = True,
    ) -> tuple[AnalysisResult, float]:
        """Return ``(AnalysisResult, duration_ms)`` for *product*.

        With *use_llm* the method tries the installed Ollama models first;
        the deterministic rule-based engine always runs, so a valid result
        is **always** returned (and instantly when *use_llm* is False).
        """
        start = time.perf_counter()
        rules = self._rule_based_fallback(product)

        if use_llm and OLLAMA_AVAILABLE:
            prompt = self._build_prompt(product, user_preferences)
            for model_name in self.models_to_try():
                try:
                    raw = self._call_ollama(model_name, prompt)
                    result = self._merge_with_rules(self._parse_raw(raw), rules)
                    self.last_engine = model_name
                    duration_ms = (time.perf_counter() - start) * 1000.0
                    return result, duration_ms
                except Exception:  # noqa: BLE001  – intentional broad catch
                    continue

        # Deterministic rules (Ollama missing, not running, or both models failed)
        self.last_engine = "rule-based"
        duration_ms = (time.perf_counter() - start) * 1000.0
        return rules, duration_ms

    @staticmethod
    def _merge_with_rules(llm: AnalysisResult, rules: AnalysisResult) -> AnalysisResult:
        """Keep the LLM's wording but never lose the deterministic findings."""
        for flag in rules.flags:
            if flag not in llm.flags:
                llm.flags.append(flag)
        for contra in rules.contradictions:
            if contra not in llm.contradictions:
                llm.contradictions.append(contra)
        order = {"unknown": 0, "low": 1, "medium": 2, "high": 3}
        if order.get(rules.risk_level, 0) > order.get(llm.risk_level, 0):
            llm.risk_level = rules.risk_level
        if not llm.summary:
            llm.summary = rules.summary
        if not llm.recommendations:
            llm.recommendations = list(rules.recommendations)
        return llm

    # ── prompt construction ───────────────────

    def _build_prompt(
        self,
        product: ProductData,
        preferences: Optional[dict] = None,
    ) -> str:
        """Build a combined system + user prompt string.

        Returns a single string whose first section is the system
        instruction and the remainder is the user-facing data block.
        """
        parts: list[str] = []

        # ---- product basics ----
        parts.append(f"Product Name: {product.name}")
        parts.append(f"Brand: {product.brand or 'N/A'}")
        parts.append(f"Barcode: {product.barcode or 'N/A'}")
        parts.append("")

        # ---- ingredients ----
        parts.append("## Ingredients")
        parts.append(product.ingredients_text or "Not available")
        parts.append("")

        # ---- nutriments ----
        parts.append("## Key Nutrient Values (per 100 g/ml)")
        if product.nutriments:
            for key, val in sorted(product.nutriments.items()):
                parts.append(f"  - {key}: {val}")
        else:
            parts.append("  Not available")
        parts.append("")

        # ---- scores ----
        parts.append("## Scores")
        parts.append(
            f"  NutriScore grade: {product.nutriscore or 'N/A'}"
        )
        parts.append(
            f"  NOVA group: {product.nova_group if product.nova_group is not None else 'N/A'}"
        )
        parts.append("")

        # ---- allergens / traces ----
        parts.append("## Allergens & Traces")
        parts.append(
            f"  Allergens: {', '.join(product.allergens) if product.allergens else 'None listed'}"
        )
        parts.append(
            f"  Traces: {', '.join(product.traces) if product.traces else 'None listed'}"
        )
        parts.append("")

        # ---- claims & labels ----
        parts.append("## Front-of-Pack Claims / Labels")
        all_claims = list(product.front_claims) + list(product.labels)
        parts.append(
            ", ".join(all_claims) if all_claims else "None"
        )
        parts.append("")

        # ---- analysis tags ----
        if product.ingredients_analysis_tags:
            parts.append("## Ingredient Analysis Tags")
            parts.append(", ".join(product.ingredients_analysis_tags))
            parts.append("")

        # ---- user preferences ----
        if preferences:
            parts.append("## User Dietary Preferences")
            if "diet_type" in preferences:
                parts.append(f"  Diet type: {preferences['diet_type']}")
            if "allergens" in preferences:
                parts.append(
                    f"  Allergens to avoid: {', '.join(preferences['allergens'])}"
                )
            if "avoid_ingredients" in preferences:
                parts.append(
                    f"  Ingredient restrictions: {', '.join(preferences['avoid_ingredients'])}"
                )
            if preferences.get("sugar_limit_g") is not None:
                parts.append(f"  Max sugar: {preferences['sugar_limit_g']} g/100g")
            if preferences.get("salt_limit_g") is not None:
                parts.append(f"  Max salt: {preferences['salt_limit_g']} g/100g")
            for nutrient, limit in (preferences.get("nutrient_limits") or {}).items():
                parts.append(f"  Max {nutrient}: {limit}")
            parts.append("")

        # ---- regulatory grounding (RAG) ----
        guidance = self._guidance_for(product)
        if guidance:
            parts.append("## Reference Guidelines (FSSAI / WHO / ICMR-NIN)")
            parts.extend(f"  - {g}" for g in guidance)
            parts.append("")

        # ---- closing instruction ----
        parts.append(
            "Provide your analysis as JSON matching the required schema. "
            "Include specific contradictions between claims and actual data. "
            "Set confidence between 0-1 based on data completeness."
        )

        user_prompt = "\n".join(parts)

        # Return the combined prompt; the caller splits system vs user.
        return f"{_SYSTEM_PROMPT}\n\n---\n\n{user_prompt}"

    # ── Ollama call ───────────────────────────

    def _call_ollama(self, model: str, prompt: str) -> dict:
        """Call Ollama chat endpoint and return parsed JSON dict.

        Raises ``RuntimeError`` on any failure so the caller can
        fall through to the next strategy.
        """
        if not OLLAMA_AVAILABLE:
            raise RuntimeError("Ollama Python package is not installed.")

        # Split the combined prompt into system / user parts.
        separator = "\n\n---\n\n"
        if separator in prompt:
            system_part, user_part = prompt.split(separator, 1)
        else:
            system_part = _SYSTEM_PROMPT
            user_part = prompt

        try:
            client = ollama.Client(timeout=float(os.getenv("OLLAMA_TIMEOUT", "120")))
            response = client.chat(
                model=model,
                messages=[
                    {"role": "system", "content": system_part},
                    {"role": "user", "content": user_part},
                ],
                format=ANALYSIS_SCHEMA,
                options={"temperature": 0, "num_predict": 900},
            )
        except Exception as exc:
            raise RuntimeError(
                f"Ollama chat call failed for model '{model}': {exc}"
            ) from exc

        # Extract content from response
        try:
            content: str = response.message.content  # type: ignore[union-attr]
        except AttributeError:
            # Fallback for dict-like responses from older ollama versions
            try:
                content = response["message"]["content"]  # type: ignore[index]
            except (KeyError, TypeError) as exc:
                raise RuntimeError(
                    f"Cannot extract message content from Ollama response: {exc}"
                ) from exc

        if not content or not content.strip():
            raise RuntimeError("Ollama returned empty content.")

        try:
            parsed: dict = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Ollama response is not valid JSON: {exc}"
            ) from exc

        return parsed

    # ── response parsing ──────────────────────

    @staticmethod
    def _parse_raw(raw: dict) -> AnalysisResult:
        """Convert a raw JSON dict into a validated ``AnalysisResult``.

        Unknown keys are silently ignored; missing optional keys get
        defaults from the Pydantic model.
        """
        # Clamp confidence into [0, 1]
        confidence = raw.get("confidence", 0.0)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        raw["confidence"] = confidence

        # Normalise risk_level
        risk = str(raw.get("risk_level", "unknown")).lower()
        if risk not in {"low", "medium", "high", "unknown"}:
            risk = "unknown"
        raw["risk_level"] = risk

        # Ensure list fields are lists
        for list_key in (
            "flags",
            "contradictions",
            "preference_violations",
            "recommendations",
        ):
            val = raw.get(list_key)
            if not isinstance(val, list):
                raw[list_key] = [] if val is None else [str(val)]

        # Ensure string fields
        if "summary" not in raw or not isinstance(raw["summary"], str):
            raw["summary"] = ""
        if "disclaimer" not in raw or not isinstance(raw["disclaimer"], str):
            raw["disclaimer"] = _DISCLAIMER

        return AnalysisResult(**{
            k: v for k, v in raw.items()
            if k in AnalysisResult.model_fields
        })

    # ── rule-based fallback ───────────────────

    def _rule_based_fallback(self, product: ProductData) -> AnalysisResult:
        """Deterministic analysis when no LLM is available.

        Examines nutrient thresholds, NOVA group, allergens, ingredient
        analysis tags, and front-of-pack contradictions to produce a
        fully-populated ``AnalysisResult``.
        """
        flags: list[str] = []
        recommendations: list[str] = []

        # ---- nutrient threshold flags ----
        sugar = product.nutriments.get("sugar_100g", 0.0)
        fat = product.nutriments.get("fat_100g", 0.0)
        sat_fat = product.nutriments.get("saturated_fat_100g", 0.0)
        salt = product.nutriments.get("salt_100g", 0.0)

        if sugar > 12.5:
            flags.append("high_sugar")
            recommendations.append(
                f"Sugar is {sugar:.1f} g/100 g — consider a lower-sugar alternative."
            )
        is_drink = _looks_like_drink(product)
        ing_text = (product.ingredients_text or "").lower()
        added_sugar = not ing_text or bool(
            # English plus the other languages Open Food Facts commonly returns
            re.search(
                r"sugar|syrup|glucose|fructose|dextrose|sucrose|invert|az[uú]car|sucre|zucker|"
                r"a[cç][uú]car|zucchero|suiker|cukier|sirop|jarabe",
                ing_text,
            )
        )
        if is_drink and added_sugar and sugar > 5.0:
            flags.append("sugary_drink")
            recommendations.append(
                f"Sugary drink: {sugar:.1f} g sugar per 100 ml is about {sugar * 3.3:.0f} g "
                f"(~{sugar * 3.3 / 4.2:.0f} teaspoons) in a 330 ml serving."
            )
        if fat > 17.5:
            flags.append("high_fat")
            recommendations.append(
                f"Total fat is {fat:.1f} g/100 g — look for reduced-fat options."
            )
        if sat_fat > 5.0:
            flags.append("high_saturated_fat")
            recommendations.append(
                f"Saturated fat is {sat_fat:.1f} g/100 g — exceeds recommended threshold."
            )
        if salt > 1.5:
            flags.append("high_sodium")
            recommendations.append(
                f"Salt is {salt:.1f} g/100 g — choose lower-sodium products."
            )

        # ---- NOVA group ----
        if product.nova_group == 4:
            flags.append("ultra_processed")
            recommendations.append(
                "NOVA 4 (ultra-processed) — prefer minimally processed foods."
            )
        elif product.nova_group == 3:
            flags.append("processed")
            recommendations.append(
                "NOVA 3 (processed) — moderate consumption recommended."
            )

        # ---- allergens ----
        for allergen in product.allergens:
            normalised = allergen.strip().lower()
            if normalised:
                flags.append(f"contains_allergen:{normalised}")

        # ---- ingredient analysis tags ----
        lowered_tags = [t.lower() for t in product.ingredients_analysis_tags]

        ingredients_lower = (product.ingredients_text or "").lower()
        if (
            _has_palm_tag(lowered_tags)
            or "palm oil" in ingredients_lower
            or "palmolein" in ingredients_lower
            or "palm fat" in ingredients_lower
        ):
            flags.append("contains_palm_oil")
            recommendations.append(
                "Contains palm oil — environmental and health considerations."
            )

        if any("non-vegan" in tag or "non vegan" in tag for tag in lowered_tags):
            flags.append("not_vegan")

        # Informational: preservatives present (E200–E299 or named ones)
        found_preservatives = [p for p in _NAMED_PRESERVATIVES if re.search(rf"\b{re.escape(p)}\b", ingredients_lower)]
        if _PRESERVATIVE_E_PATTERN.search(ingredients_lower) or found_preservatives:
            flags.append("contains_preservatives")
            recommendations.append(
                "Contains preservatives"
                + (f" ({', '.join(found_preservatives)})" if found_preservatives else " (E200–E299)")
                + " — generally permitted, but worth knowing if you prefer fresher foods."
            )

        # ---- contradictions ----
        contradictions = self._check_contradictions(product)

        # ---- risk level ----
        # Allergens are a risk only for people who have that allergy: they are
        # reported as flags and checked against each diet profile, but they do
        # not make a product less healthy for everyone else.
        informational = {"contains_preservatives", "not_vegan"}
        concern_count = len([
            f for f in flags
            if f not in informational and not f.startswith(("contains_allergen:", "may_contain:"))
        ])
        if concern_count == 0:
            risk_level = "low"
        elif concern_count == 1:
            risk_level = "low"
        elif concern_count <= 3:
            risk_level = "medium"
        else:
            risk_level = "high"

        # Bump risk if sugar or salt is above the FSA "high" line regardless of
        # flag count (22.5 g sugar / 1.5 g salt per 100 g).
        if sugar > 22.5 or salt > 1.5:
            risk_level = "high"
        # Ultra-processed drinks with added sugar (sodas, sweetened juice drinks)
        # are the largest single source of added sugar in most diets (WHO).
        if "sugary_drink" in flags and "ultra_processed" in flags:
            risk_level = "high"

        # ---- summary ----
        summary_parts: list[str] = []
        brand = f" by {product.brand}" if product.brand else ""
        nutrient_bits = []
        if "high_sugar" in flags:
            nutrient_bits.append(f"a lot of sugar ({sugar:g} g per 100 {'ml' if is_drink else 'g'})")
        elif "sugary_drink" in flags:
            nutrient_bits.append(f"a lot of sugar for a drink ({sugar:g} g per 100 ml)")
        if "high_fat" in flags:
            nutrient_bits.append(f"high fat ({fat:g} g)")
        if "high_saturated_fat" in flags:
            nutrient_bits.append(f"high saturated fat ({sat_fat:g} g)")
        if "high_sodium" in flags:
            nutrient_bits.append(f"high salt ({salt:g} g)")
        allergens = [f.split(":", 1)[1] for f in flags if f.startswith("contains_allergen:")]

        if nutrient_bits:
            summary_parts.append(f"{product.name}{brand} packs {_join_words(nutrient_bits)}.")
        elif product.nutriments:
            summary_parts.append(
                f"{product.name}{brand} stays within the usual sugar, fat and salt limits."
            )
        else:
            summary_parts.append(
                f"No nutrition values are on file for {product.name}{brand}, "
                "so sugar, fat and salt could not be checked."
            )
        if product.nova_group == 4:
            summary_parts.append("It is ultra-processed (NOVA 4).")
        elif product.nova_group == 3:
            summary_parts.append("It is a processed food (NOVA 3).")
        if "contains_palm_oil" in flags:
            summary_parts.append("The ingredient list includes palm oil.")
        if allergens:
            summary_parts.append(f"Declared allergens: {_join_words(allergens)}.")
        if contradictions:
            summary_parts.append(
                f"Heads up: {len(contradictions)} claim(s) on the pack don't match the actual data."
            )

        summary = " ".join(summary_parts)

        # ---- confidence ----
        confidence = round(product.data_completeness * 0.7, 2)
        confidence = max(0.0, min(1.0, confidence))

        if not recommendations:
            recommendations.append(
                "No specific nutritional concerns detected based on available data."
            )

        return AnalysisResult(
            summary=summary,
            flags=flags,
            risk_level=risk_level,
            contradictions=contradictions,
            preference_violations=[],
            confidence=confidence,
            recommendations=recommendations,
            disclaimer=_DISCLAIMER,
        )

    # ── contradiction detection ───────────────

    def _check_contradictions(self, product: ProductData) -> list[str]:
        """Rule-based contradiction checks between claims and product data.

        Compares front-of-pack claims / labels against actual
        ingredients and nutrient values.
        """
        contradictions: list[str] = []

        # Combine all claim sources, normalised to lower-case
        all_claims_raw: list[str] = list(product.front_claims) + list(product.labels)
        claims_lower: str = " ".join(c.lower() for c in all_claims_raw)
        ingredients_lower: str = product.ingredients_text.lower()
        analysis_tags_lower: list[str] = [
            t.lower() for t in product.ingredients_analysis_tags
        ]

        # Nutrient values (safe defaults)
        sugar = product.nutriments.get(
            "sugars_100g", product.nutriments.get("sugar_100g", 0.0)
        )
        fat = product.nutriments.get("fat_100g", 0.0)
        salt = product.nutriments.get("salt_100g", 0.0)

        # ── Sugar-free claim ─────────────────
        sugar_free_patterns = ["sugar free", "no sugar", "zero sugar", "sugar-free"]
        if any(pat in claims_lower for pat in sugar_free_patterns):
            if sugar > 0.5:
                contradictions.append(
                    f"Claims 'sugar free' but contains {sugar:.1f} g sugar per 100 g "
                    f"(threshold: ≤ 0.5 g)."
                )

        # ── Preservative-free claim ──────────
        preservative_free_patterns = [
            "no preservatives",
            "preservative free",
            "preservative-free",
            "without preservatives",
        ]
        if any(pat in claims_lower for pat in preservative_free_patterns):
            # Check for E200–E299 codes
            if _PRESERVATIVE_E_PATTERN.search(ingredients_lower):
                contradictions.append(
                    "Claims 'no preservatives' but ingredient list contains "
                    "E-number additives in the E200–E299 preservative range."
                )
            # Check for named preservatives
            found_preservatives = [
                p for p in _NAMED_PRESERVATIVES if p in ingredients_lower
            ]
            if found_preservatives:
                contradictions.append(
                    f"Claims 'no preservatives' but ingredient list contains: "
                    f"{', '.join(found_preservatives)}."
                )

        # ── Natural claim ────────────────────
        natural_patterns = [
            "100% natural",
            "all natural",
            "all-natural",
        ]
        has_natural_claim = any(pat in claims_lower for pat in natural_patterns)
        # Also check for standalone "natural" but only in claims, not as substring
        if not has_natural_claim:
            for claim_raw in all_claims_raw:
                if claim_raw.strip().lower() == "natural":
                    has_natural_claim = True
                    break

        if has_natural_claim:
            found_artificial = [
                m for m in _ARTIFICIAL_MARKERS if m in ingredients_lower
            ]
            if found_artificial:
                contradictions.append(
                    f"Claims 'natural' but ingredient list contains: "
                    f"{', '.join(found_artificial)}."
                )

        # ── Palm-oil-free claim ──────────────
        palm_oil_free_patterns = [
            "no palm oil",
            "palm oil free",
            "palm-oil-free",
            "without palm oil",
        ]
        if any(pat in claims_lower for pat in palm_oil_free_patterns):
            has_palm_in_ingredients = "palm oil" in ingredients_lower
            has_palm_in_tags = _has_palm_tag(analysis_tags_lower)
            if has_palm_in_ingredients or has_palm_in_tags:
                contradictions.append(
                    "Claims 'no palm oil' but palm oil detected in "
                    "ingredients or analysis tags."
                )

        # ── Vegan claim ──────────────────────
        vegan_patterns = ["vegan", "100% vegan", "plant-based"]
        if any(pat in claims_lower for pat in vegan_patterns):
            if any(
                "non-vegan" in tag or "non vegan" in tag
                for tag in analysis_tags_lower
            ):
                contradictions.append(
                    "Claims 'vegan' but ingredient analysis tags indicate "
                    "non-vegan ingredients."
                )

        # ── Low-fat claim ────────────────────
        low_fat_patterns = ["low fat", "low-fat", "lite fat", "light fat"]
        if any(pat in claims_lower for pat in low_fat_patterns):
            if fat > 3.0:
                contradictions.append(
                    f"Claims 'low fat' but contains {fat:.1f} g fat per 100 g "
                    f"(threshold: ≤ 3.0 g)."
                )

        # ── Low-sodium / low-salt claim ──────
        low_salt_patterns = [
            "low sodium",
            "low-sodium",
            "low salt",
            "low-salt",
        ]
        if any(pat in claims_lower for pat in low_salt_patterns):
            if salt > 0.3:
                contradictions.append(
                    f"Claims 'low salt/sodium' but contains {salt:.1f} g salt "
                    f"per 100 g (threshold: ≤ 0.3 g)."
                )

        return contradictions
