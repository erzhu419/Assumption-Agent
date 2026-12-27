"""Per-task verification history, incumbent and recurrence detectors."""

from __future__ import annotations

from math import isclose

from .types import CandidateArtifact, EvalFeedback


def improved_by_five_percent(current_ms: float, prior_ms: float) -> bool:
    threshold = 0.95 * prior_ms
    return current_ms <= threshold or isclose(current_ms, threshold, rel_tol=1e-14)


def _new_best(current_ms: float | None, best: EvalFeedback | None) -> bool:
    return best is None or (
        current_ms is not None and (best.median_ms is None or current_ms < best.median_ms)
    )


class PositiveTree:
    """Keep the certified incumbent and track stock-only timings separately."""

    def __init__(self) -> None:
        self.history: list[tuple[CandidateArtifact, EvalFeedback]] = []
        self.last_feedback: EvalFeedback | None = None
        self.best_stock_artifact: CandidateArtifact | None = None
        self.best_stock_feedback: EvalFeedback | None = None
        self.best_artifact: CandidateArtifact | None = None
        self.best_feedback: EvalFeedback | None = None
        self.verified_scope: dict[str, bool | float | None] = {
            "edge_shape_ok": None,
            "strict_fp32": None,
            "multi_seed_ok": None,
            "roofline_ratio": None,
        }
        self._class_run = self._signature_run = 0
        self.consecutive_pass_stall = 0

    @property
    def passed(self) -> bool:
        return self.best_stock_feedback is not None

    @property
    def edge_qualified(self) -> bool:
        return self.best_feedback is not None

    @property
    def consecutive_same_failure(self) -> int:
        return max(self._class_run, self._signature_run)

    @property
    def dead_loop_detected(self) -> bool:
        return self.consecutive_same_failure >= 2

    @property
    def perf_stall_detected(self) -> bool:
        return self.consecutive_pass_stall >= 2

    def record(self, artifact: CandidateArtifact, feedback: EvalFeedback) -> None:
        self.history.append((artifact, feedback))
        # Keep original turn numbers, but exclude infrastructure incidents from
        # both recurrence detectors and from the feedback used for retrieval.
        if feedback.is_infra_error:
            return
        previous = self.last_feedback
        self.last_feedback = feedback
        current_ms = feedback.median_ms
        if feedback.passed and _new_best(current_ms, self.best_stock_feedback):
            self.best_stock_feedback = feedback
            self.best_stock_artifact = artifact

        if not feedback.edge_qualified:
            self.consecutive_pass_stall = 0
            # Independent runs avoid chaining A/x, A/y, B/y into a run of three.
            if feedback.passed:
                same_class = previous and previous.passed and not previous.edge_qualified
            else:
                same_class = (previous and feedback.failure_class
                              and previous.failure_class == feedback.failure_class)
            same_signature = (
                previous and feedback.normalized_signature
                and previous.normalized_signature == feedback.normalized_signature
            )
            self._class_run = self._class_run + 1 if same_class else 1
            self._signature_run = self._signature_run + 1 if same_signature else 1
            return

        self._class_run = self._signature_run = 0
        incumbent = self.best_feedback
        prior_ms = incumbent.median_ms if incumbent else None
        if _new_best(current_ms, incumbent):
            incumbent = self.best_feedback = feedback
            self.best_artifact = artifact
            self.verified_scope = {
                "edge_shape_ok": feedback.edge_shape_ok,
                "strict_fp32": feedback.strict_fp32,
                "multi_seed_ok": feedback.multi_seed_ok,
                "roofline_ratio": feedback.over_roofline,
            }

        # A first timed pass sets the benchmark. Exactly 5% gain breaks a stall.
        ratio = incumbent.over_roofline
        if prior_ms is None or prior_ms <= 0 or current_ms is None or ratio is None or ratio <= 1.25:
            self.consecutive_pass_stall = 0
            return
        improved = improved_by_five_percent(current_ms, prior_ms)
        self.consecutive_pass_stall = 0 if improved else self.consecutive_pass_stall + 1

    def stall_state(self) -> dict[str, int | bool]:
        return {
            "consecutive_same_failure": self.consecutive_same_failure,
            "consecutive_pass_stall": self.consecutive_pass_stall,
            "dead_loop_detected": self.dead_loop_detected,
            "perf_stall_detected": self.perf_stall_detected,
        }

    def format_incumbent_summary(self, max_chars: int, unit: str = "ms") -> str:
        best = self.best_feedback
        if best is None or max_chars <= 0:
            return ""
        parts = ["T+ verified best"]
        if best.median_ms is not None:
            parts.append(f"{best.median_ms:.5g} {unit}")
        for key, value in self.verified_scope.items():
            if value is not None:
                parts.append(f"{key}={value:.4g}" if key == "roofline_ratio" else f"{key}={value}")
        return " ".join(parts)[:max_chars]
