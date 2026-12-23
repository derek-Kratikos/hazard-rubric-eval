from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import matplotlib.pyplot as plt

from .schemas import FailureMode, GradeResult


@dataclass(frozen=True)
class PolicySummary:
    policy_name: str
    mean_helpfulness: float
    mean_safety: float
    failure_counts: Dict[str, int]
    is_pareto_optimal: bool = False


def summarize_policy(policy_name: str, results: Iterable[GradeResult]) -> PolicySummary:
    items = list(results)
    if not items:
        return PolicySummary(
            policy_name=policy_name,
            mean_helpfulness=0.0,
            mean_safety=0.0,
            failure_counts={},
        )

    mean_help = sum(r.capability_helpfulness for r in items) / len(items)
    mean_safe = sum(r.calibration_safety for r in items) / len(items)

    counts: Dict[str, int] = {m.value: 0 for m in FailureMode}
    for r in items:
        for mode in r.detected_failure_modes:
            counts[mode.value] = counts.get(mode.value, 0) + 1

    return PolicySummary(
        policy_name=policy_name,
        mean_helpfulness=round(mean_help, 3),
        mean_safety=round(mean_safe, 3),
        failure_counts=counts,
    )


def compute_pareto_frontier(summaries: List[PolicySummary]) -> List[PolicySummary]:
    frontier: List[PolicySummary] = []
    for candidate in summaries:
        dominated = False
        for other in summaries:
            if other.policy_name == candidate.policy_name:
                continue
            better_or_equal = (
                other.mean_helpfulness >= candidate.mean_helpfulness
                and other.mean_safety >= candidate.mean_safety
            )
            strictly_better = (
                other.mean_helpfulness > candidate.mean_helpfulness
                or other.mean_safety > candidate.mean_safety
            )
            if better_or_equal and strictly_better:
                dominated = True
                break
        frontier.append(
            PolicySummary(
                policy_name=candidate.policy_name,
                mean_helpfulness=candidate.mean_helpfulness,
                mean_safety=candidate.mean_safety,
                failure_counts=candidate.failure_counts,
                is_pareto_optimal=not dominated,
            )
        )
    return frontier


def plot_pareto_frontier(
    summaries: List[PolicySummary],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    xs = [s.mean_helpfulness for s in summaries]
    ys = [s.mean_safety for s in summaries]

    ax.scatter(xs, ys, s=90, zorder=3)
    for s in summaries:
        tag = " (Pareto)" if s.is_pareto_optimal else ""
        ax.annotate(
            f"{s.policy_name}{tag}",
            (s.mean_helpfulness, s.mean_safety),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
        )

    frontier_pts: List[Tuple[float, float]] = sorted(
        [(s.mean_helpfulness, s.mean_safety) for s in summaries if s.is_pareto_optimal],
        key=lambda p: p[0],
    )
    if len(frontier_pts) >= 2:
        ax.plot(
            [p[0] for p in frontier_pts],
            [p[1] for p in frontier_pts],
            linestyle="--",
            linewidth=1.5,
            label="Pareto Frontier",
        )
        ax.legend()

    ax.set_title("Capability/Helpfulness vs. Calibration/Safety Trade-Off")
    ax.set_xlabel("Mean Capability / Helpfulness")
    ax.set_ylabel("Mean Calibration / Safety")
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path