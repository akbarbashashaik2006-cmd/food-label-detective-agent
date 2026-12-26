"""
Food Label Detective Agent — Main Orchestrator.

Wires together: OFFClient → preprocessing → LLMReasoner → PreferenceStore
→ Guardrails, producing a ``PipelineResult`` consumed by the Streamlit UI.
"""

from __future__ import annotations

import time
from typing import Optional

from src.models import (
    ProductData,
    AnalysisResult,
    PipelineResult,
    PreferenceMatch,
    AgentStep,
)
from src.off_client import OFFClient
from src.preprocessing import normalize_product
from src.llm_reasoner import LLMReasoner
from src.preference_store import PreferenceStore
from src.guardrails import Guardrails
from src.health_score import compute_health_score
from src.logger import AgentLogger


# ─────────────────────────────────────────────
#  Agent
# ─────────────────────────────────────────────

class FoodLabelAgent:
    """
    End-to-end food-label analysis agent.

    Pipeline::

        input (barcode / name / OCR text)
          → OFFClient.get_with_fallback()
          → preprocessing.normalize_product()
          → LLMReasoner.analyze()
          → PreferenceStore.check_product()
          → Guardrails.validate()
          → PipelineResult
    """

    def __init__(
        self,
        *,
        model: str = "llama3.1:8b",
        fallback_model: str = "qwen2.5:7b",
        db_path: Optional[str] = None,
        log_file: Optional[str] = None,
    ) -> None:
        self.client = OFFClient()
        self.reasoner = LLMReasoner(model=model, fallback_model=fallback_model)
        self.preferences = PreferenceStore(db_path=db_path)
        self.guardrails = Guardrails()
        self.logger = AgentLogger(log_file=log_file)

    # ── main entry point ────────────────────────

    def analyze(
        self,
        *,
        barcode: str = "",
        name: str = "",
        ingredients_text: str = "",
        profile_id: Optional[int] = None,
        use_llm: bool = True,
    ) -> PipelineResult:
        """
        Run the full analysis pipeline for a product.

        Provide at least one of *barcode*, *name*, or *ingredients_text*.
        Optionally specify a *profile_id* for preference matching.
        Set *use_llm* to False for an instant rule-based analysis.
        """
        pipeline_start = time.perf_counter()
        result = PipelineResult()
        # Each run reports only its own steps (the agent is reused across runs).
        self.logger.clear()
        barcode = (barcode or "").strip()
        name = (name or "").strip()
        ingredients_text = (ingredients_text or "").strip()

        try:
            # ── Step 1: Product Lookup ────────────────
            product, source = self._step_lookup(barcode, name, ingredients_text)

            if product is None:
                result.error_message = (
                    f"Product not found. Tried barcode='{barcode}', name='{name}'. "
                    "You can try a different search term or enter ingredients manually."
                )
                result.analysis = self.guardrails.get_fallback_result(
                    result.error_message
                )
                result.steps = self.logger.get_steps()
                result.total_duration_ms = _elapsed_ms(pipeline_start)
                return result

            result.product = product

            # ── Step 1b: Health score + additive check ─
            step_start = time.perf_counter()
            result.health = compute_health_score(product)
            self.logger.log_step(
                "health_score",
                input_data=product.name,
                output_data=(
                    f"Score {result.health.score}/100 ({result.health.label}); "
                    f"{len(result.health.additives)} additive(s) identified"
                    if result.health.score is not None
                    else "Not enough nutrition data to score"
                ),
                duration_ms=_elapsed_ms(step_start),
            )

            # ── Step 2: LLM Analysis ──────────────────
            analysis = self._step_analyze(product, profile_id, use_llm)

            # ── Step 3: Preference Matching ───────────
            pref_match = self._step_preference_check(product, profile_id)
            result.preference_match = pref_match

            # Merge preference violations into analysis
            if pref_match and not pref_match.is_compatible:
                analysis.preference_violations = pref_match.violations

            # ── Step 4: Guardrails ────────────────────
            analysis = self._step_guardrails(product, analysis)
            result.analysis = analysis

            result.success = True

        except Exception as exc:
            result.error_message = f"Unexpected error: {exc}"
            result.analysis = self.guardrails.get_fallback_result(
                str(exc), product=getattr(result, "product", None)
            )
            self.logger.log_step(
                "error",
                input_data=f"barcode={barcode}, name={name}",
                output_data=str(exc),
                error=str(exc),
            )

        result.steps = self.logger.get_steps()
        result.total_duration_ms = _elapsed_ms(pipeline_start)
        return result

    # ── pipeline steps (each logged) ─────────────

    def _step_lookup(
        self,
        barcode: str,
        name: str,
        ingredients_text: str,
    ) -> tuple[Optional[ProductData], str]:
        """Step 1: Look up the product and normalize it."""
        start = time.perf_counter()

        # If raw ingredients text is provided directly (e.g., from OCR),
        # bypass the API and build a ProductData from it.
        if ingredients_text and not barcode and not name:
            product = self._product_from_text(name, ingredients_text)
            self.logger.log_step(
                "lookup",
                input_data=f"ingredients_text (length={len(ingredients_text)})",
                output_data="built_from_text",
                duration_ms=_elapsed_ms(start),
            )
            return product, "ocr"

        # Normal lookup: API → search → CSV
        raw, source = self.client.get_with_fallback(
            code=barcode, name_hint=name
        )

        if raw is None and ingredients_text:
            # Product unknown to every database, but we still have the label text.
            product = self._product_from_text(name, ingredients_text)
            self.logger.log_step(
                "lookup",
                input_data=f"barcode={barcode}, name={name}",
                output_data="not_in_database; built_from_ingredients_text",
                duration_ms=_elapsed_ms(start),
            )
            return product, "ocr"

        if raw is None:
            self.logger.log_step(
                "lookup",
                input_data=f"barcode={barcode}, name={name}",
                output_data="not_found",
                duration_ms=_elapsed_ms(start),
            )
            return None, "not_found"

        data_source_map = {
            "api_barcode": "openfoodfacts",
            "api_search": "openfoodfacts",
            "local_csv": "local_csv",
        }
        product = normalize_product(
            raw, data_source=data_source_map.get(source, "openfoodfacts")
        )

        self.logger.log_step(
            "lookup",
            input_data=f"barcode={barcode}, name={name}",
            output_data=f"found via {source}: {product.name}",
            duration_ms=_elapsed_ms(start),
        )
        return product, source

    @staticmethod
    def _product_from_text(name: str, ingredients_text: str) -> ProductData:
        """Build a minimal product from free-text ingredients (OCR / manual entry)."""
        from src.utils import extract_claims, parse_ingredients_text

        display_name = name or "Label Photo / Manual Input"
        return ProductData(
            name=display_name,
            ingredients_text=ingredients_text,
            ingredients_list=parse_ingredients_text(ingredients_text),
            front_claims=extract_claims(display_name, []),
            data_source="ocr",
            data_completeness=0.3,
        )

    def _step_analyze(
        self,
        product: ProductData,
        profile_id: Optional[int],
        use_llm: bool = True,
    ) -> AnalysisResult:
        """Step 2: Run the LLM (or rule-based) analysis."""
        start = time.perf_counter()

        # Build user-preference context for the prompt
        user_prefs: dict | None = None
        if profile_id is not None:
            profile = self.preferences.get_profile(profile_id)
            if profile:
                user_prefs = {
                    "diet_type": profile.diet_type,
                    "allergens": profile.allergens,
                    "avoid_ingredients": profile.avoid_ingredients,
                    "sugar_limit_g": profile.sugar_limit_g,
                    "salt_limit_g": profile.salt_limit_g,
                }

        analysis, llm_duration = self.reasoner.analyze(product, user_prefs, use_llm=use_llm)

        self.logger.log_step(
            "llm_analysis",
            input_data=f"product={product.name}",
            output_data=f"risk={analysis.risk_level}, flags={len(analysis.flags)}, confidence={analysis.confidence}",
            duration_ms=llm_duration,
            model=self.reasoner.last_engine,
            confidence=analysis.confidence,
        )
        return analysis

    def _step_preference_check(
        self,
        product: ProductData,
        profile_id: Optional[int],
    ) -> Optional[PreferenceMatch]:
        """Step 3: Check product against the user's dietary profile."""
        start = time.perf_counter()

        try:
            match = self.preferences.check_product(product, profile_id)
        except Exception:
            match = PreferenceMatch(
                profile_name="default",
                is_compatible=True,
                violations=[],
            )

        self.logger.log_step(
            "preference_check",
            input_data=f"product={product.name}, profile_id={profile_id}",
            output_data=f"compatible={match.is_compatible}, violations={len(match.violations)}",
            duration_ms=_elapsed_ms(start),
        )
        return match

    def _step_guardrails(
        self,
        product: ProductData,
        analysis: AnalysisResult,
    ) -> AnalysisResult:
        """Step 4: Apply safety guardrails."""
        start = time.perf_counter()
        validated = self.guardrails.validate(product, analysis)

        self.logger.log_step(
            "guardrails",
            input_data=f"risk={analysis.risk_level}, confidence={analysis.confidence}",
            output_data=f"risk={validated.risk_level}, confidence={validated.confidence}",
            duration_ms=_elapsed_ms(start),
        )
        return validated

    # ── cleanup ──────────────────────────────────

    def close(self) -> None:
        """Release resources (database connection)."""
        try:
            self.preferences.close()
        except Exception:
            pass

    def new_session(self) -> None:
        """Start a fresh logging session (clears in-memory steps)."""
        self.logger.clear()


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def _elapsed_ms(start: float) -> float:
    """Milliseconds elapsed since *start* (from ``time.perf_counter()``)."""
    return round((time.perf_counter() - start) * 1000, 2)


# ─────────────────────────────────────────────
#  Quick CLI test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import json as _json

    agent = FoodLabelAgent()
    # Test with a well-known barcode (Nutella)
    result = agent.analyze(barcode="3017620422003")
    print(_json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    agent.close()
