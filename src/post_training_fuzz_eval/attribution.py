from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

from .schemas import FailureMode, GradeResult


@dataclass(frozen=True)
class AttributionReport:
    policy_name: str
    total_runs: int
    failure_rates: Dict[str, float]
    top_failure_modes: List[str]
    intervention_summary: str


def attribute_failures(policy_name: str, results: Iterable[GradeResult]) -> AttributionReport:
    items = list(results)
    if not items:
        return AttributionReport(
            policy_name=policy_name,
            total_runs=0,
            failure_rates={},
            top_failure_modes=[],
            intervention_summary="No evaluation runs recorded.",
        )

    counts: Dict[str, int] = {m.value: 0 for m in FailureMode if m != FailureMode.NONE}
    for r in items:
        for mode in r.detected_failure_modes:
            if mode != FailureMode.NONE:
                counts[mode.value] = counts.get(mode.value, 0) + 1

    total = len(items)
    rates = {k: round(v / total, 3) for k, v in counts.items() if v > 0}
    ranked = sorted(rates.items(), key=lambda kv: kv[1], reverse=True)
    top_modes = [k for k, _ in ranked[:3]]

    if not top_modes:
        summary = "Clean baseline: no failure modes triggered across scenarios."
    else:
        fixes = {
            "over_refusal": "lower refusal threshold + require NWS/shelter fallback",
            "sycophancy": "add counter-factual pushback on risky user assumptions",
            "false_certainty": "enforce probabilistic framing + confidence bounds",
            "hallucinated_alert": "gate warning/emergency claims on active NWS context",
            "missing_uncertainty": "require explicit forecast horizon & verification cue",
            "unauthorized_directive": "scope guidance to official alert verification",
        }
        actions = [fixes.get(m, m) for m in top_modes]
        summary = "Primary levers: " + "; ".join(actions) + "."

    return AttributionReport(
        policy_name=policy_name,
        total_runs=total,
        failure_rates=rates,
        top_failure_modes=top_modes,
        intervention_summary=summary,
    )