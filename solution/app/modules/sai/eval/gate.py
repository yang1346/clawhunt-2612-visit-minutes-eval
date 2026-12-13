"""Threshold gate: the three contracted thresholds, and the non-zero exit.

The thresholds are the buyer's, not ours: Schema 通过率 ≥ 98%、needs 召回率 ≥ 85%、
臆造率 ≤ 5%. A missed threshold must make the command exit **non-zero** -- that is
the whole point of an offline evaluation harness wired into CI. There is no
"warn only" mode and no way to relax a bound from the command line of the shipped
command; :func:`evaluate_thresholds` takes the bounds as arguments so the tests can
prove that the gate *does* fail when a run is degraded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

#: Exit code returned when the run completed but missed a threshold.
EXIT_THRESHOLD_MISSED = 2
#: Exit code returned when the harness itself could not run (bad eval set, etc.).
EXIT_HARNESS_ERROR = 3


@dataclass(frozen=True)
class Threshold:
    """One contracted bound."""

    name: str
    metric: str
    op: str  # ">=" or "<="
    bound: float
    description: str


#: The contracted thresholds, exactly as written in the task description.
THRESHOLDS: Sequence[Threshold] = (
    Threshold("schema_pass_rate", "schema_pass_rate", ">=", 0.98, "Schema 通过率 ≥ 98%"),
    Threshold("needs_recall", "needs_recall", ">=", 0.85, "needs 召回率 ≥ 85%"),
    Threshold("hallucination_rate", "hallucination_rate", "<=", 0.05, "臆造率 ≤ 5%"),
)


@dataclass
class ThresholdResult:
    """Outcome of one threshold."""

    name: str
    metric: str
    op: str
    bound: float
    value: Optional[float]
    description: str

    @property
    def passed(self) -> bool:
        """True when the measured value satisfies the bound (a missing value fails)."""
        if self.value is None:
            return False
        if self.op == ">=":
            return self.value >= self.bound
        return self.value <= self.bound

    def as_dict(self) -> Dict[str, Any]:
        """Serialise for the JSON report."""
        return {
            "name": self.name,
            "metric": self.metric,
            "op": self.op,
            "bound": self.bound,
            "value": self.value,
            "passed": self.passed,
            "description": self.description,
        }


@dataclass
class GateVerdict:
    """The whole gate decision."""

    results: List[ThresholdResult]

    @property
    def passed(self) -> bool:
        """True only when every threshold passed."""
        return all(result.passed for result in self.results)

    @property
    def failed(self) -> List[ThresholdResult]:
        """Thresholds that were missed."""
        return [result for result in self.results if not result.passed]

    def exit_code(self) -> int:
        """``0`` when every threshold passed, else :data:`EXIT_THRESHOLD_MISSED`."""
        return 0 if self.passed else EXIT_THRESHOLD_MISSED

    def as_dict(self) -> Dict[str, Any]:
        """Serialise for the JSON report."""
        return {
            "passed": self.passed,
            "exit_code": self.exit_code(),
            "results": [result.as_dict() for result in self.results],
            "missed": [result.name for result in self.failed],
        }


def evaluate_thresholds(
    measured: Mapping[str, Optional[float]],
    thresholds: Sequence[Threshold] = THRESHOLDS,
) -> GateVerdict:
    """Compare ``measured`` against ``thresholds`` (a missing metric fails)."""
    results: List[ThresholdResult] = []
    for threshold in thresholds:
        results.append(
            ThresholdResult(
                name=threshold.name,
                metric=threshold.metric,
                op=threshold.op,
                bound=threshold.bound,
                value=measured.get(threshold.metric),
                description=threshold.description,
            )
        )
    return GateVerdict(results)


__all__ = [
    "EXIT_HARNESS_ERROR",
    "EXIT_THRESHOLD_MISSED",
    "GateVerdict",
    "THRESHOLDS",
    "Threshold",
    "ThresholdResult",
    "evaluate_thresholds",
]
