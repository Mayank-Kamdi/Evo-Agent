"""
Regression-Aware Validation Gate for Evo-Agent.

Prevents harmful harness commits by performing paired per-task comparison between
candidate H' and incumbent H_0 over shared task instances, computing paired delta,
paired t-statistic, LCB change, and per-task regressions exceeding tolerance delta.
"""

import math
import statistics
from typing import Any, Callable, Dict, List, Optional

from ..state import lower_confidence_bound
from .estimator import extract_task_score
from .models import RegressionResult


def _extract_task_score_map(metrics: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Build {task_id: scalar_score} from benchmark metrics dict."""
    if not isinstance(metrics, dict):
        return {}
    task_results = metrics.get("task_results", [])
    if not isinstance(task_results, list):
        return {}
    out: Dict[str, float] = {}
    for idx, r in enumerate(task_results):
        if not isinstance(r, dict):
            continue
        tid = str(r.get("task_id") or r.get("id") or f"task_{idx}")
        out[tid] = extract_task_score(r)
    return out


class RegressionValidationGate:
    """Paired incumbent-vs-candidate validation gate before commit acceptance."""

    def __init__(
        self,
        regression_tolerance: float = 0.05,
        min_improvement: float = 0.0,
        max_allowed_task_regressions: int = 0,
        require_shared_tasks: bool = True,
    ):
        self.regression_tolerance = float(regression_tolerance)
        self.min_improvement = float(min_improvement)
        self.max_allowed_task_regressions = int(max_allowed_task_regressions)
        self.require_shared_tasks = bool(require_shared_tasks)

    def compare_task_metrics(
        self,
        candidate_metrics: Optional[Dict[str, Any]],
        incumbent_metrics: Optional[Dict[str, Any]],
        candidate_hash: str = "",
        incumbent_hash: str = "",
        lcb_zscore: float = 0.5,
    ) -> RegressionResult:
        """Compare candidate H' vs incumbent H_0 on overlapping task_ids."""
        cand_map = _extract_task_score_map(candidate_metrics)
        inc_map = _extract_task_score_map(incumbent_metrics)
        shared_ids = sorted(set(cand_map.keys()) & set(inc_map.keys()))

        # Check for crashes on candidate side
        cand_errors = 0
        if isinstance(candidate_metrics, dict):
            err = candidate_metrics.get("execution_errors", 0)
            cand_errors = len(err) if isinstance(err, list) else int(err or 0)
        if cand_errors > 0:
            return RegressionResult(
                accepted=False,
                candidate_hash=candidate_hash,
                incumbent_hash=incumbent_hash,
                shared_task_count=len(shared_ids),
                candidate_mean=0.0,
                incumbent_mean=statistics.fmean(inc_map.values()) if inc_map else 0.0,
                delta_mean=-1.0,
                candidate_lcb=0.0,
                incumbent_lcb=lower_confidence_bound(list(inc_map.values()), z=lcb_zscore) if inc_map else 0.0,
                delta_lcb=-1.0,
                paired_t_stat=None,
                rollback_triggered=True,
                reason=f"Candidate harness crashed on {cand_errors} task(s); regression gate vetoed commit.",
            )

        if not shared_ids:
            cand_mean = statistics.fmean(cand_map.values()) if cand_map else 0.0
            inc_mean = statistics.fmean(inc_map.values()) if inc_map else 0.0
            if not inc_map or not self.require_shared_tasks:
                accepted = (cand_mean - inc_mean) >= -self.regression_tolerance
                return RegressionResult(
                    accepted=accepted,
                    candidate_hash=candidate_hash,
                    incumbent_hash=incumbent_hash,
                    shared_task_count=0,
                    candidate_mean=round(cand_mean, 4),
                    incumbent_mean=round(inc_mean, 4),
                    delta_mean=round(cand_mean - inc_mean, 4),
                    candidate_lcb=round(cand_mean, 4),
                    incumbent_lcb=round(inc_mean, 4),
                    delta_lcb=round(cand_mean - inc_mean, 4),
                    paired_t_stat=None,
                    rollback_triggered=not accepted,
                    reason=(
                        "No incumbent baseline recorded yet; bootstrap candidate permitted."
                        if not inc_map
                        else f"Aggregate comparison (no shared IDs): delta={cand_mean - inc_mean:+.4f}"
                    ),
                )
            return RegressionResult(
                accepted=False,
                candidate_hash=candidate_hash,
                incumbent_hash=incumbent_hash,
                shared_task_count=0,
                candidate_mean=round(cand_mean, 4),
                incumbent_mean=round(inc_mean, 4),
                delta_mean=round(cand_mean - inc_mean, 4),
                candidate_lcb=0.0,
                incumbent_lcb=0.0,
                delta_lcb=0.0,
                paired_t_stat=None,
                rollback_triggered=True,
                reason="No shared task IDs between candidate H' and incumbent H0.",
            )

        cand_scores = [cand_map[tid] for tid in shared_ids]
        inc_scores = [inc_map[tid] for tid in shared_ids]
        deltas = [c - i for c, i in zip(cand_scores, inc_scores)]
        per_task_deltas = {tid: round(d, 4) for tid, d in zip(shared_ids, deltas)}

        cand_mean = statistics.fmean(cand_scores)
        inc_mean = statistics.fmean(inc_scores)
        delta_mean = statistics.fmean(deltas)
        cand_lcb = lower_confidence_bound(cand_scores, z=lcb_zscore)
        inc_lcb = lower_confidence_bound(inc_scores, z=lcb_zscore)
        delta_lcb = cand_lcb - inc_lcb

        t_stat: Optional[float] = None
        n = len(deltas)
        if n >= 2:
            sd = statistics.stdev(deltas)
            if sd > 1e-12:
                t_stat = delta_mean / (sd / math.sqrt(n))

        regressions: List[Dict[str, Any]] = []
        for tid, inc_v, cand_v, delta in zip(shared_ids, inc_scores, cand_scores, deltas):
            if inc_v > 0.0 and delta < -self.regression_tolerance:
                regressions.append({
                    "task_id": tid,
                    "incumbent": round(inc_v, 4),
                    "candidate": round(cand_v, 4),
                    "delta": round(delta, 4),
                })

        max_reg = min(deltas) if deltas else 0.0

        rejected_reasons: List[str] = []
        if len(regressions) > self.max_allowed_task_regressions:
            worst = min(regressions, key=lambda r: r["delta"])
            rejected_reasons.append(
                f"{len(regressions)} task regression(s) detected beyond tolerance {self.regression_tolerance:.2f} "
                f"(worst: {worst['task_id']} {worst['incumbent']:.3f} -> {worst['candidate']:.3f})"
            )
        if delta_mean < -self.regression_tolerance:
            rejected_reasons.append(
                f"Mean paired delta {delta_mean:+.4f} < -{self.regression_tolerance:.2f}"
            )
        if delta_mean < self.min_improvement:
            rejected_reasons.append(
                f"Paired gain {delta_mean:+.4f} below minimum threshold {self.min_improvement:+.4f}"
            )

        accepted = len(rejected_reasons) == 0
        reason = (
            f"Paired validation passed ({len(shared_ids)} shared task(s), "
            f"delta={delta_mean:+.4f}, delta_lcb={delta_lcb:+.4f}, regressions=0)."
            if accepted
            else "; ".join(rejected_reasons)
        )

        return RegressionResult(
            accepted=accepted,
            candidate_hash=candidate_hash,
            incumbent_hash=incumbent_hash,
            shared_task_count=len(shared_ids),
            candidate_mean=round(cand_mean, 4),
            incumbent_mean=round(inc_mean, 4),
            delta_mean=round(delta_mean, 4),
            candidate_lcb=round(cand_lcb, 4),
            incumbent_lcb=round(inc_lcb, 4),
            delta_lcb=round(delta_lcb, 4),
            paired_t_stat=round(t_stat, 4) if t_stat is not None else None,
            per_task_deltas=per_task_deltas,
            regressions=regressions,
            max_regression=round(max_reg, 4),
            rollback_triggered=not accepted,
            reason=reason,
        )

    def validate_candidate(
        self,
        candidate_metrics: Optional[Dict[str, Any]],
        incumbent_metrics: Optional[Dict[str, Any]],
        candidate_hash: str = "",
        incumbent_hash: str = "",
        paired_evaluator: Optional[Callable[[List[str]], Dict[str, Any]]] = None,
        lcb_zscore: float = 0.5,
    ) -> RegressionResult:
        """Run paired regression validation, optionally re-evaluating missing shared tasks."""
        cand_map = _extract_task_score_map(candidate_metrics)
        inc_map = _extract_task_score_map(incumbent_metrics)
        shared_ids = sorted(set(cand_map.keys()) & set(inc_map.keys()))

        # If tasks drifted (e.g. dynamic sampling) and a live paired callback is available,
        # evaluate candidate on incumbent's exact task IDs so pairing is unconfounded.
        if (not shared_ids) and inc_map and paired_evaluator is not None:
            paired_metrics = paired_evaluator(sorted(inc_map.keys()))
            if isinstance(paired_metrics, dict):
                candidate_metrics = paired_metrics

        return self.compare_task_metrics(
            candidate_metrics=candidate_metrics,
            incumbent_metrics=incumbent_metrics,
            candidate_hash=candidate_hash,
            incumbent_hash=incumbent_hash,
            lcb_zscore=lcb_zscore,
        )
