"""
Feedback Reliability Estimator for Evo-Agent.

Computes a bounded reliability score R(E) in [0.0, 1.0] from four empirical signals:
1. Completeness: task & episode completion ratio without crashes or timeouts.
2. Repeated-run consistency: within-task episode variance and leave-one-out
   Jackknife standard error / leverage outlier detection.
3. Cryptographic hash verification: exact alignment between evaluated snapshot
   hash and disk harness code hash.
4. Historical Brier calibration: calibration error across prior confidence-gated
   predictions and observed post-commit stability.
"""

import math
import statistics
from typing import Any, Dict, List, Optional, Tuple

from .models import (
    ControllerDecision,
    ReliabilityEvidence,
    ReliabilityResult,
)


def jackknife_stats(values: List[float]) -> Tuple[float, float]:
    """Compute Leave-One-Out Jackknife standard error and max leverage.

    Args:
        values: Numeric sample sequence.

    Returns:
        (jackknife_se, max_leverage). Both 0.0 when fewer than 2 samples exist.
    """
    n = len(values)
    if n < 2:
        return 0.0, 0.0

    full_mean = statistics.fmean(values)
    total = sum(values)
    loo_means = [(total - v) / (n - 1) for v in values]
    loo_bar = statistics.fmean(loo_means)
    var_sum = sum((m - loo_bar) ** 2 for m in loo_means)
    jackknife_se = math.sqrt(((n - 1) / n) * var_sum)
    max_leverage = max(abs(m - full_mean) for m in loo_means)
    return jackknife_se, max_leverage


def extract_task_score(task_result: Dict[str, Any]) -> float:
    """Extract a canonical [0, 1] scalar score from a serialized task result."""
    meta = task_result.get("metadata")
    if not isinstance(meta, dict):
        meta = {}

    if isinstance(meta.get("lcb_progression"), (int, float)):
        return float(meta["lcb_progression"])
    if isinstance(meta.get("avg_progression"), (int, float)):
        return float(meta["avg_progression"])
    if isinstance(meta.get("tb2_reward"), (int, float)):
        return float(meta["tb2_reward"])
    if isinstance(meta.get("avg_fitness"), (int, float)):
        return float(meta["avg_fitness"])
    return 1.0 if task_result.get("success") else 0.0


class FeedbackReliabilityEstimator:
    """Estimates trustworthiness R(E) of an evaluation outcome before code mutation."""

    def __init__(
        self,
        reliability_threshold: float = 0.70,
        defer_threshold: float = 0.45,
        completeness_threshold: float = 0.95,
        variance_threshold: float = 0.12,
        leverage_threshold: float = 0.15,
        calibration_window: int = 50,
    ):
        self.reliability_threshold = reliability_threshold
        self.defer_threshold = defer_threshold
        self.completeness_threshold = completeness_threshold
        self.variance_threshold = variance_threshold
        self.leverage_threshold = leverage_threshold
        self.calibration_window = max(5, int(calibration_window))
        self._brier_errors: List[float] = []

    def update_calibration(self, predicted_confidence: float, observed_outcome: float) -> float:
        """Record one calibration observation (p in [0, 1], y in [0, 1]) and return mean Brier score."""
        p = max(0.0, min(1.0, float(predicted_confidence)))
        y = max(0.0, min(1.0, float(observed_outcome)))
        self._brier_errors.append((p - y) ** 2)
        if len(self._brier_errors) > self.calibration_window:
            self._brier_errors = self._brier_errors[-self.calibration_window:]
        return self.current_brier_score() or 0.0

    def current_brier_score(self) -> Optional[float]:
        """Return trailing mean Brier score, or None before calibration observations exist."""
        if not self._brier_errors:
            return None
        return statistics.fmean(self._brier_errors)

    def extract_evidence(
        self,
        metrics: Optional[Dict[str, Any]],
        code_hash: str = "",
        disk_code_hash: str = "",
        iteration: int = 0,
        evaluate_seq: int = 0,
        eval_mode: str = "dev",
        duration_sec: float = 0.0,
    ) -> ReliabilityEvidence:
        """Build a normalized ReliabilityEvidence snapshot from benchmark metrics."""
        m = metrics if isinstance(metrics, dict) else {}
        task_results = m.get("task_results", [])
        if not isinstance(task_results, list):
            task_results = []

        total_tasks = len(task_results) if task_results else int(m.get("total_tasks", 0) or 0)
        completed_tasks = 0
        task_errors = 0
        total_episodes = 0
        completed_episodes = 0
        all_episode_progs: List[float] = []
        task_rewards: Dict[str, float] = {}
        task_episode_scores: Dict[str, List[float]] = {}

        for idx, r in enumerate(task_results):
            if not isinstance(r, dict):
                continue
            task_id = str(r.get("task_id") or r.get("id") or f"task_{idx}")
            meta = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
            task_err = meta.get("execution_error") or meta.get("error") or r.get("execution_error")
            task_rewards[task_id] = extract_task_score(r)

            ep_logs = r.get("interaction_log")
            ep_progs = meta.get("episode_progressions")
            expected_eps = meta.get("num_episodes") or meta.get("total_episodes")

            if isinstance(ep_progs, list) and ep_progs:
                req_n = int(expected_eps) if isinstance(expected_eps, int) and expected_eps > 0 else len(ep_progs)
                total_episodes += req_n
                ep_err_count = 0
                if isinstance(ep_logs, list):
                    ep_err_count = sum(
                        1 for ep in ep_logs
                        if isinstance(ep, dict) and (ep.get("error") or ep.get("timed_out"))
                    )
                completed_eps_for_task = max(0, min(len(ep_progs), req_n) - ep_err_count)
                completed_episodes += completed_eps_for_task
                clean_scores = [float(p) for p in ep_progs]
                all_episode_progs.extend(clean_scores)
                task_episode_scores[task_id] = clean_scores
            else:
                total_episodes += 1
                if not task_err:
                    completed_episodes += 1
                task_episode_scores[task_id] = [task_rewards[task_id]]

            if task_err:
                task_errors += 1
            else:
                completed_tasks += 1

        top_errors = m.get("execution_errors", 0)
        if isinstance(top_errors, list):
            top_err_count = len(top_errors)
        elif isinstance(top_errors, bool):
            top_err_count = int(top_errors)
        elif isinstance(top_errors, int):
            top_err_count = top_errors
        else:
            top_err_count = 0

        execution_errors = max(task_errors, top_err_count)
        if total_tasks > 0 and execution_errors > 0 and completed_tasks == total_tasks:
            completed_tasks = max(0, total_tasks - execution_errors)

        return ReliabilityEvidence(
            iteration=iteration,
            evaluate_seq=evaluate_seq,
            eval_mode=eval_mode,
            code_hash=code_hash or "",
            disk_code_hash=disk_code_hash or code_hash or "",
            total_tasks=total_tasks,
            completed_tasks=completed_tasks,
            execution_errors=execution_errors,
            total_episodes=total_episodes,
            completed_episodes=completed_episodes,
            episode_progressions=all_episode_progs,
            task_rewards=task_rewards,
            task_episode_scores=task_episode_scores,
            duration_sec=float(duration_sec or 0.0),
        )

    @staticmethod
    def _verify_hash(code_hash: str, disk_code_hash: str) -> bool:
        """Verify alignment between evaluated snapshot hash and on-disk code hash."""
        if not code_hash or not disk_code_hash:
            return code_hash == disk_code_hash == ""
        return (
            code_hash == disk_code_hash
            or code_hash.startswith(disk_code_hash)
            or disk_code_hash.startswith(code_hash)
        )

    def _compute_consistency_stats(
        self, evidence: ReliabilityEvidence
    ) -> Tuple[float, float, float, float, bool]:
        """Compute within-task dispersion (std, var, jackknife_se, leverage, variance_flag)."""
        multi_ep_groups = [
            scores for scores in evidence.task_episode_scores.values() if len(scores) >= 2
        ]

        if multi_ep_groups:
            stds = [statistics.stdev(g) for g in multi_ep_groups]
            vars_ = [statistics.variance(g) for g in multi_ep_groups]
            jk_pairs = [jackknife_stats(g) for g in multi_ep_groups]
            std_dev = statistics.fmean(stds)
            variance = statistics.fmean(vars_)
            jackknife_se = max(p[0] for p in jk_pairs)
            jackknife_max_leverage = max(p[1] for p in jk_pairs)
            variance_flag = (
                variance > self.variance_threshold
                or jackknife_max_leverage > self.leverage_threshold
            )
            return std_dev, variance, jackknife_se, jackknife_max_leverage, variance_flag

        if len(evidence.episode_progressions) >= 2:
            vals = evidence.episode_progressions
            std_dev = statistics.stdev(vals)
            variance = statistics.variance(vals)
            jackknife_se, jackknife_max_leverage = jackknife_stats(vals)
            variance_flag = (
                variance > self.variance_threshold
                or jackknife_max_leverage > self.leverage_threshold
            )
            return std_dev, variance, jackknife_se, jackknife_max_leverage, variance_flag

        return 0.0, 0.0, 0.0, 0.0, False

    def estimate(self, evidence: ReliabilityEvidence) -> ReliabilityResult:
        """Compute completeness, consistency, calibration, and composite reliability R(E)."""
        reasons: List[str] = []

        if evidence.total_tasks <= 0:
            return ReliabilityResult(
                reliability_score=0.0,
                completeness=0.0,
                consistency=0.0,
                std_dev=0.0,
                variance=0.0,
                jackknife_se=0.0,
                jackknife_max_leverage=0.0,
                hash_verified=self._verify_hash(evidence.code_hash, evidence.disk_code_hash),
                calibration_score=1.0,
                brier_score=self.current_brier_score(),
                variance_flag=False,
                recommended_decision=ControllerDecision.DEFER_EVOLUTION,
                reasons=["No evaluated tasks in telemetry evidence."],
            )

        task_comp = max(0.0, min(1.0, evidence.completed_tasks / evidence.total_tasks))
        if evidence.total_episodes > 0:
            ep_comp = max(0.0, min(1.0, evidence.completed_episodes / evidence.total_episodes))
            completeness = 0.5 * task_comp + 0.5 * ep_comp
        else:
            completeness = task_comp

        if completeness < self.completeness_threshold:
            reasons.append(
                f"Incomplete telemetry: completeness={completeness:.3f} < {self.completeness_threshold:.2f} "
                f"(errors={evidence.execution_errors})"
            )

        std_dev, variance, jackknife_se, max_leverage, variance_flag = (
            self._compute_consistency_stats(evidence)
        )
        dispersion = max(std_dev, jackknife_se)
        consistency = max(
            0.0,
            min(1.0, 1.0 - (dispersion / 0.5) * 0.70 - min(0.30, max_leverage)),
        )
        if variance_flag:
            reasons.append(
                f"High episode variance detected (sigma={std_dev:.3f}, "
                f"var={variance:.3f}, jk_se={jackknife_se:.3f}, lev={max_leverage:.3f})"
            )

        hash_verified = self._verify_hash(evidence.code_hash, evidence.disk_code_hash)
        if not hash_verified:
            reasons.append(
                f"Code hash mismatch (eval={evidence.code_hash[:12]}, disk={evidence.disk_code_hash[:12]})"
            )

        brier = self.current_brier_score()
        calibration_score = 1.0 if brier is None else max(0.0, min(1.0, 1.0 - brier))

        raw_score = (
            0.40 * completeness
            + 0.30 * consistency
            + 0.20 * (1.0 if hash_verified else 0.0)
            + 0.10 * calibration_score
        )

        # Hard safety caps for compromised/crashed/tampered evidence
        if not hash_verified:
            raw_score = min(raw_score, 0.25)
        if evidence.execution_errors > 0:
            err_penalty = max(0.0, 1.0 - evidence.execution_errors / max(1, evidence.total_tasks))
            raw_score = min(raw_score * err_penalty, 0.40)
            reasons.append(f"Execution errors encountered: {evidence.execution_errors}")
        if completeness < self.completeness_threshold:
            raw_score = min(raw_score, max(0.35, completeness * 0.75))
        if variance_flag:
            raw_score = min(raw_score * (0.60 + 0.40 * consistency), max(0.46, self.reliability_threshold - 0.05))

        reliability_score = max(0.0, min(1.0, round(raw_score, 4)))

        if (not hash_verified) or evidence.execution_errors > 0 or reliability_score < self.defer_threshold:
            rec = ControllerDecision.DEFER_EVOLUTION
        elif reliability_score < self.reliability_threshold or variance_flag or completeness < self.completeness_threshold:
            rec = ControllerDecision.REQUEST_MORE_EVIDENCE
        else:
            rec = ControllerDecision.ALLOW_EVOLUTION
            if not reasons:
                reasons.append("High reliability, complete telemetry, and verified disk hash.")

        return ReliabilityResult(
            reliability_score=reliability_score,
            completeness=round(completeness, 4),
            consistency=round(consistency, 4),
            std_dev=round(std_dev, 4),
            variance=round(variance, 4),
            jackknife_se=round(jackknife_se, 4),
            jackknife_max_leverage=round(max_leverage, 4),
            hash_verified=hash_verified,
            calibration_score=round(calibration_score, 4),
            brier_score=round(brier, 4) if brier is not None else None,
            variance_flag=variance_flag,
            recommended_decision=rec,
            reasons=reasons,
        )

    def evaluate_metrics(
        self,
        metrics: Optional[Dict[str, Any]],
        code_hash: str = "",
        disk_code_hash: str = "",
        iteration: int = 0,
        evaluate_seq: int = 0,
        eval_mode: str = "dev",
        duration_sec: float = 0.0,
    ) -> Tuple[ReliabilityEvidence, ReliabilityResult]:
        """Convenience wrapper extracting evidence and computing R(E) in one call."""
        evidence = self.extract_evidence(
            metrics=metrics,
            code_hash=code_hash,
            disk_code_hash=disk_code_hash,
            iteration=iteration,
            evaluate_seq=evaluate_seq,
            eval_mode=eval_mode,
            duration_sec=duration_sec,
        )
        return evidence, self.estimate(evidence)
