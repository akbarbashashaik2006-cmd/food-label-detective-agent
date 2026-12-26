"""
Shared data models for the Food Label Detective Agent.

All modules import types from here to ensure a single source of truth
for the data structures flowing through the pipeline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
#  Enums
# ─────────────────────────────────────────────

class RiskLevel(str, Enum):
    """Health-risk classification for a product."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class DietType(str, Enum):
    """Supported dietary profiles."""
    NONE = "none"
    VEGETARIAN = "vegetarian"
    VEGAN = "vegan"
    PESCATARIAN = "pescatarian"
    KETO = "keto"
    DIABETIC_FRIENDLY = "diabetic_friendly"


# ─────────────────────────────────────────────
#  Product data (dataclass — from preprocessing)
# ─────────────────────────────────────────────

@dataclass
class ProductData:
    """
    Normalized product information extracted from Open Food Facts.

    Every field has a safe default so partial OFF data never crashes
    the pipeline.
    """
    barcode: str = ""
    name: str = "Unknown Product"
    brand: str = ""
    categories: list[str] = field(default_factory=list)

    # Ingredients
    ingredients_text: str = ""
    ingredients_list: list[str] = field(default_factory=list)
    ingredients_analysis_tags: list[str] = field(default_factory=list)
    additives: list[str] = field(default_factory=list)   # OFF additives_tags, e.g. "e322i"

    # Nutrition (per 100 g / 100 ml)
    nutriments: dict[str, float] = field(default_factory=dict)

    # Scores
    nutriscore: Optional[str] = None          # "a" – "e"
    nova_group: Optional[int] = None          # 1 – 4

    # Safety
    allergens: list[str] = field(default_factory=list)
    traces: list[str] = field(default_factory=list)

    # Labels & claims
    labels: list[str] = field(default_factory=list)
    front_claims: list[str] = field(default_factory=list)

    # Media
    image_url: Optional[str] = None

    # Quality
    data_completeness: float = 0.0            # 0 – 1
    data_source: str = "openfoodfacts"        # "openfoodfacts" | "local_csv" | "ocr"

    def to_dict(self) -> dict:
        """Serialize to plain dict for JSON logging / LLM prompt."""
        return asdict(self)

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


# ─────────────────────────────────────────────
#  LLM analysis result (Pydantic — for structured output)
# ─────────────────────────────────────────────

class AnalysisResult(BaseModel):
    """
    Structured output from the LLM reasoner.

    Enforced via Ollama's `format=` parameter so the model always
    returns valid JSON matching this schema.
    """
    summary: str = Field(
        default="",
        description="2-3 sentence plain-English explanation of the product",
    )
    flags: list[str] = Field(
        default_factory=list,
        description=(
            "List of concern flags, e.g. 'high_sugar', "
            "'contains_allergen:milk', 'ultra_processed'"
        ),
    )
    risk_level: str = Field(
        default="unknown",
        description="Overall risk: low / medium / high / unknown",
    )
    contradictions: list[str] = Field(
        default_factory=list,
        description="Front-of-pack claim vs. actual data mismatches",
    )
    preference_violations: list[str] = Field(
        default_factory=list,
        description="Which user dietary preferences are violated and why",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Agent confidence in the analysis (0–1)",
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description="Actionable advice for the consumer",
    )
    disclaimer: str = Field(
        default=(
            "⚠️ Not medical advice — verify allergy information "
            "with the product packaging and manufacturer."
        ),
        description="Mandatory safety disclaimer",
    )


# ─────────────────────────────────────────────
#  Preference matching
# ─────────────────────────────────────────────

@dataclass
class UserProfile:
    """A single dietary profile (one per family member)."""
    id: int = 0
    name: str = "Default"
    diet_type: str = DietType.NONE.value
    allergens: list[str] = field(default_factory=list)
    sugar_limit_g: Optional[float] = None     # per 100 g
    salt_limit_g: Optional[float] = None      # per 100 g
    avoid_ingredients: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class PreferenceMatch:
    """Result of checking a product against a user profile."""
    profile_name: str = ""
    is_compatible: bool = True
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────
#  Agent step log entry
# ─────────────────────────────────────────────

@dataclass
class AgentStep:
    """Single step in the agent's reasoning chain — logged to JSONL."""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    step: str = ""
    input_data: str = ""
    output_data: str = ""
    duration_ms: float = 0.0
    model: str = ""
    confidence: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


# ─────────────────────────────────────────────
#  Full pipeline result (returned to UI)
# ─────────────────────────────────────────────

@dataclass
class PipelineResult:
    """Complete result from a single product analysis run."""
    product: Optional[ProductData] = None
    analysis: Optional[AnalysisResult] = None
    preference_match: Optional[PreferenceMatch] = None
    health: Optional[Any] = None              # src.health_score.HealthScore
    steps: list[AgentStep] = field(default_factory=list)
    success: bool = False
    error_message: str = ""
    total_duration_ms: float = 0.0

    def to_dict(self) -> dict:
        d = {
            "success": self.success,
            "error_message": self.error_message,
            "total_duration_ms": self.total_duration_ms,
        }
        if self.product:
            d["product"] = self.product.to_dict()
        if self.analysis:
            d["analysis"] = self.analysis.model_dump()
        if self.preference_match:
            d["preference_match"] = self.preference_match.to_dict()
        if self.health is not None:
            d["health"] = self.health.to_dict()
        d["steps"] = [s.to_dict() for s in self.steps]
        return d
