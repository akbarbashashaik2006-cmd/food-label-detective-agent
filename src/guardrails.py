"""
Safety guardrails for the Food Label Detective agent pipeline.

Every ``AnalysisResult`` passes through :class:`Guardrails.validate`
before reaching the user.  The guardrails enforce disclaimers, adjust
confidence based on data quality, add warnings for missing data,
sanitise any medical-sounding language from LLM output, and ensure
the risk level is always a valid enum value.
"""

from __future__ import annotations

import re
from typing import Optional

from src.models import ProductData, AnalysisResult, RiskLevel


# ─────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────

DISCLAIMER: str = (
    "⚠️ Not medical advice — verify allergy information "
    "with the product packaging and manufacturer."
)

LOW_CONFIDENCE_THRESHOLD: float = 0.5
INCOMPLETE_DATA_THRESHOLD: float = 0.5

# Phrases that, if found in LLM output, indicate medical advice
_MEDICAL_PHRASES: list[str] = [
    "you should stop taking",
    "consult your doctor",
    "diagnos",
    "prescri",
    "treat ",
    "cure ",
    "medical condition",
]

_MEDICAL_RE = re.compile(
    "|".join(re.escape(p) for p in _MEDICAL_PHRASES),
    re.IGNORECASE,
)

_VALID_RISK_LEVELS: set[str] = {
    RiskLevel.LOW.value,
    RiskLevel.MEDIUM.value,
    RiskLevel.HIGH.value,
    RiskLevel.UNKNOWN.value,
}


class Guardrails:
    """
    Post-processing safety layer applied to every analysis result.

    Usage::

        guardrails = Guardrails()
        safe_result = guardrails.validate(product, raw_llm_result)
    """

    # ── public API ─────────────────────────────

    def validate(
        self,
        product: ProductData,
        analysis: AnalysisResult,
    ) -> AnalysisResult:
        """
        Apply all guardrail checks and return the modified result.

        The original ``analysis`` object is mutated in place and also
        returned for convenience.

        Steps:
          1. Force the mandatory safety disclaimer.
          2. Adjust confidence based on data completeness.
          3. Add warnings for missing / incomplete data.
          4. Sanitise medical-sounding claims.
          5. Validate the risk-level enum value.
        """
        # 1. Mandatory disclaimer — always overwrite
        analysis.disclaimer = DISCLAIMER

        # 2. Confidence adjustment
        self._adjust_confidence(product, analysis)

        # 3. Data-gap warnings
        self._add_data_warnings(product, analysis)

        # 4. Medical-claim sanitisation
        self._sanitize_medical_claims(analysis)

        # 5. Risk-level validation
        self._validate_risk_level(analysis)

        return analysis

    def get_fallback_result(
        self,
        error_msg: str,
        product: Optional[ProductData] = None,
    ) -> AnalysisResult:
        """
        Return a safe ``AnalysisResult`` when the pipeline errors out.

        Args:
            error_msg: Human-readable error description.
            product:   If available, used to infer obvious flags
                       (e.g. allergens, ultra-processed).
        """
        flags: list[str] = ["analysis_error"]
        recommendations: list[str] = []

        if product is not None:
            # Surface any allergens we already know about
            if product.allergens:
                for allergen in product.allergens:
                    flag = f"contains_allergen:{allergen.lower().strip()}"
                    if flag not in flags:
                        flags.append(flag)

            # Surface traces
            if product.traces:
                for trace in product.traces:
                    flag = f"may_contain:{trace.lower().strip()}"
                    if flag not in flags:
                        flags.append(flag)

            # Ultra-processed flag (NOVA group 4)
            if product.nova_group is not None and product.nova_group == 4:
                flags.append("ultra_processed")

            # Poor Nutri-Score
            if product.nutriscore and product.nutriscore.lower() in ("d", "e"):
                flags.append(f"nutriscore_{product.nutriscore.lower()}")

            # Provide a basic recommendation when we have partial data
            if product.allergens or product.traces:
                recommendations.append(
                    "This product lists allergens — check the packaging carefully."
                )

        return AnalysisResult(
            summary=f"Analysis could not be completed: {error_msg}",
            flags=flags,
            risk_level=RiskLevel.UNKNOWN.value,
            contradictions=[],
            preference_violations=[],
            confidence=0.0,
            recommendations=recommendations,
            disclaimer=DISCLAIMER,
        )

    # ── private helpers ────────────────────────

    def _adjust_confidence(
        self,
        product: ProductData,
        analysis: AnalysisResult,
    ) -> None:
        """
        Composite confidence = LLM confidence × 0.6 + data completeness × 0.4.

        If data completeness is below the threshold the confidence is
        hard-capped at 0.5 regardless of the composite score.
        """
        composite = analysis.confidence * 0.6 + product.data_completeness * 0.4

        if product.data_completeness < INCOMPLETE_DATA_THRESHOLD:
            composite = min(composite, LOW_CONFIDENCE_THRESHOLD)

        # Clamp to [0, 1]
        analysis.confidence = round(max(0.0, min(1.0, composite)), 2)

    def _add_data_warnings(
        self,
        product: ProductData,
        analysis: AnalysisResult,
    ) -> None:
        """Prepend warnings and add flags for incomplete / missing data."""

        # --- overall data completeness ---
        if product.data_completeness < INCOMPLETE_DATA_THRESHOLD:
            if not analysis.summary.startswith("[Limited Data]"):
                analysis.summary = "[Limited Data] " + analysis.summary

            if "incomplete_data" not in analysis.flags:
                analysis.flags.append("incomplete_data")

            rec = (
                "Product data is incomplete — analysis may be unreliable. "
                "Verify information on the packaging."
            )
            if rec not in analysis.recommendations:
                analysis.recommendations.append(rec)

        # --- missing ingredients ---
        if not product.ingredients_text:
            if "missing_ingredients" not in analysis.flags:
                analysis.flags.append("missing_ingredients")

            rec = (
                "Ingredients list not available — allergen and additive "
                "checks could not be performed."
            )
            if rec not in analysis.recommendations:
                analysis.recommendations.append(rec)

        # --- missing nutrition ---
        if not product.nutriments:
            if "missing_nutrition" not in analysis.flags:
                analysis.flags.append("missing_nutrition")

            rec = (
                "Nutritional values not available — nutrient-based "
                "assessments are estimates."
            )
            if rec not in analysis.recommendations:
                analysis.recommendations.append(rec)

    def _sanitize_medical_claims(
        self,
        analysis: AnalysisResult,
    ) -> None:
        """
        Remove or rewrite LLM output that could be construed as
        medical advice.

        * Recommendations containing medical phrases are replaced with
          a safe generic version.
        * If the summary contains medical phrases the disclaimer is
          appended to it.
        """
        safe_replacement = (
            "For health-related concerns about this product, "
            "please consult a qualified healthcare professional."
        )

        # Sanitise recommendations
        sanitised_recs: list[str] = []
        replacement_added = False
        for rec in analysis.recommendations:
            if _MEDICAL_RE.search(rec):
                if not replacement_added:
                    sanitised_recs.append(safe_replacement)
                    replacement_added = True
                # Skip the original medical-sounding recommendation
            else:
                sanitised_recs.append(rec)
        analysis.recommendations = sanitised_recs

        # Sanitise summary
        if _MEDICAL_RE.search(analysis.summary):
            if DISCLAIMER not in analysis.summary:
                analysis.summary = analysis.summary.rstrip() + " " + DISCLAIMER

    def _validate_risk_level(
        self,
        analysis: AnalysisResult,
    ) -> None:
        """Ensure ``risk_level`` is one of the valid enum values."""
        if analysis.risk_level.lower().strip() not in _VALID_RISK_LEVELS:
            analysis.risk_level = RiskLevel.UNKNOWN.value
