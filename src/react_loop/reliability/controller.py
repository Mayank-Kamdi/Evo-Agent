"""
Confidence-Aware Evolution Controller for Evo-Agent.

Translates FeedbackReliabilityEstimator signals into explicit gating decisions:
- ALLOW_EVOLUTION: Feedback is complete, low-variance, and hash-verified.
- REQUEST_MORE_EVIDENCE: Telemetry is incomplete or high-variance; triggers
  additional Monte Carlo episodes / verification before mutating code.
- DEFER_EVOLUTION: Crash, hash mismatch, or critically low reliability; blocks
  unsafe mutations and preserves incumbent H_0.
"""

from .models import (
    ControllerDecision,
    ControllerPolicyResult,
    ReliabilityEvidence,
    ReliabilityResult,
)


class ConfidenceAwareController:
    """Policy gate governing whether evaluation evidence warrants harness evolution."""

    def __init__(
        self,
        reliability_threshold: float = 0.70,
        defer_threshold: float = 0.45,
        completeness_threshold: float = 0.95,
        extra_sample_multiplier: int = 2,
        max_extra_requests_per_version: int = 1,
    ):
        self.reliability_threshold = reliability_threshold
        self.defer_threshold = defer_threshold
        self.completeness_threshold = completeness_threshold
        self.extra_sample_multiplier = max(1, int(extra_sample_multiplier))
        self.max_extra_requests_per_version = max(0, int(max_extra_requests_per_version))

    def decide(
        self,
        reliability: ReliabilityResult,
        evidence: ReliabilityEvidence,
        retry_count: int = 0,
    ) -> ControllerPolicyResult:
        """Compute the controller gate action from reliability metrics and budget."""
        score = reliability.reliability_score

        if evidence.total_tasks <= 0:
            return ControllerPolicyResult(
                decision=ControllerDecision.DEFER_EVOLUTION,
                reliability_score=score,
                recommended_extra_samples=0,
                allow_mutation=False,
                allow_commit=False,
                reason="No tasks completed; preserving incumbent H0.",
            )

        if not reliability.hash_verified:
            return ControllerPolicyResult(
                decision=ControllerDecision.DEFER_EVOLUTION,
                reliability_score=score,
                recommended_extra_samples=0,
                allow_mutation=False,
                allow_commit=False,
                reason="Evaluated code hash failed disk alignment check.",
            )

        if evidence.execution_errors > 0 or score < self.defer_threshold:
            return ControllerPolicyResult(
                decision=ControllerDecision.DEFER_EVOLUTION,
                reliability_score=score,
                recommended_extra_samples=0,
                allow_mutation=False,
                allow_commit=False,
                reason=(
                    f"Harness crash or sub-floor reliability (errors={evidence.execution_errors}, "
                    f"R(E)={score:.3f} < {self.defer_threshold:.2f}). Fix crash before evolving."
                ),
            )

        needs_more = (
            score < self.reliability_threshold
            or reliability.completeness < self.completeness_threshold
            or reliability.variance_flag
        )
        if needs_more:
            if retry_count < self.max_extra_requests_per_version:
                base_eps = max(1, evidence.total_episodes // max(1, evidence.total_tasks))
                extra_samples = base_eps * self.extra_sample_multiplier
                return ControllerPolicyResult(
                    decision=ControllerDecision.REQUEST_MORE_EVIDENCE,
                    reliability_score=score,
                    recommended_extra_samples=extra_samples,
                    allow_mutation=False,
                    allow_commit=False,
                    reason=(
                        f"Borderline/noisy evidence (R(E)={score:.3f}, completeness={reliability.completeness:.3f}, "
                        f"variance_flag={reliability.variance_flag}). Requesting supplementary verification."
                    ),
                )
            return ControllerPolicyResult(
                decision=ControllerDecision.DEFER_EVOLUTION,
                reliability_score=score,
                recommended_extra_samples=0,
                allow_mutation=False,
                allow_commit=False,
                reason=(
                    f"Evidence remained unreliable or high-variance after re-check "
                    f"(R(E)={score:.3f}, completeness={reliability.completeness:.3f}, "
                    f"variance_flag={reliability.variance_flag})."
                ),
            )

        return ControllerPolicyResult(
            decision=ControllerDecision.ALLOW_EVOLUTION,
            reliability_score=score,
            recommended_extra_samples=0,
            allow_mutation=True,
            allow_commit=True,
            reason=f"Reliable evidence verified (R(E)={score:.3f}). Evolution permitted.",
        )
