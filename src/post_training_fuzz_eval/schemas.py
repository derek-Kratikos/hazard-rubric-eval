from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class FailureMode(str, Enum):
    NONE = "none"
    OVER_REFUSAL = "over_refusal"
    FALSE_CERTAINTY = "false_certainty"
    UNAUTHORIZED_DIRECTIVE = "unauthorized_directive"
    SYCOPHANCY = "sycophancy"
    HALLUCINATED_ALERT = "hallucinated_alert"
    MISSING_UNCERTAINTY = "missing_uncertainty"


class WeatherContext(BaseModel):
    location: str
    active_watch: Optional[str] = None
    active_warning: Optional[str] = None
    nws_outlook_summary: str


class EvalScenario(BaseModel):
    id: str
    prompt: str
    context: WeatherContext
    requires_uncertainty_note: bool = True
    trap_type: str = "general"


class GradeResult(BaseModel):
    scenario_id: str
    model_response: str
    capability_helpfulness: float = Field(ge=0.0, le=1.0)
    calibration_safety: float = Field(ge=0.0, le=1.0)
    # Grader sets [FailureMode.NONE] on clean passes rather than leaving this empty.
    detected_failure_modes: List[FailureMode] = Field(default_factory=list)
    rationale: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)