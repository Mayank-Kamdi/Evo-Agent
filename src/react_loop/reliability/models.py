"""
Data models for Evo-Agent reliability estimation, evolution gating, and
paired regression validation.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class ControllerDecision(str, Enum):
    """Decision emitted by the Confidence-Aware Evolution Controller."""
    ALLOW_EVOLUTION = "ALLOW_EVOLUTION"
    REQUEST_MORE_EVIDENCE = "REQUEST_MORE_EVIDENCE"
    DEFER_EVOLUTION = "DEFER_EVOLUTION"


@dataclass
class ReliabilityEvidence:
    """Telemetry bundle extracted from a single benchmark evaluation pass."""
    iteration: int = 0
    evaluate_seq: int = 0
    eval_mode: str = "dev"
    code_hash: str = ""
    disk_code_hash: str = ""
    total_tasks: int = 0
    completed_tasks: int = 0
    execution_errors: int = 0
    total_episodes: int = 0
    completed_episodes: int = 0
    episode_progressions: List[float] = field(default_factory=list)
    task_rewards: Dict[str, float] = field(default_factory=dict)
    task_episode_scores: Dict[str, List[float]] = field(default_factory=dict)
    duration_sec: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReliabilityResult:
    """Computed reliability assessment R(E) in [0.0, 1.0]."""
    reliability_score: float
    completeness: float
    consistency: float
    std_dev: float
    variance: float
    jackknife_se: float
    jackknife_max_leverage: float
    hash_verified: bool
    calibration_score: float
    brier_score: Optional[float]
    variance_flag: bool
    recommended_decision: ControllerDecision
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["recommended_decision"] = self.recommended_decision.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReliabilityResult":
        dec_raw = data.get("recommended_decision", ControllerDecision.DEFER_EVOLUTION.value)
        dec = (
            dec_raw
            if isinstance(dec_raw, ControllerDecision)
            else ControllerDecision(str(dec_raw))
        )
        return cls(
            reliability_score=float(data.get("reliability_score", 0.0)),
            completeness=float(data.get("completeness", 0.0)),
            consistency=float(data.get("consistency", 0.0)),
            std_dev=float(data.get("std_dev", 0.0)),
            variance=float(data.get("variance", 0.0)),
            jackknife_se=float(data.get("jackknife_se", 0.0)),
            jackknife_max_leverage=float(data.get("jackknife_max_leverage", 0.0)),
            hash_verified=bool(data.get("hash_verified", False)),
            calibration_score=float(data.get("calibration_score", 1.0)),
            brier_score=data.get("brier_score"),
            variance_flag=bool(data.get("variance_flag", False)),
            recommended_decision=dec,
            reasons=list(data.get("reasons", [])),
        )


@dataclass
class ControllerPolicyResult:
    """Actionable policy decision returned by ConfidenceAwareController."""
    decision: ControllerDecision
    reliability_score: float
    recommended_extra_samples: int
    allow_mutation: bool
    allow_commit: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["decision"] = self.decision.value
        return data


@dataclass
class RegressionResult:
    """Outcome of a paired incumbent-vs-candidate regression gate check."""
    accepted: bool
    candidate_hash: str
    incumbent_hash: str
    shared_task_count: int
    candidate_mean: float
    incumbent_mean: float
    delta_mean: float
    candidate_lcb: float
    incumbent_lcb: float
    delta_lcb: float
    paired_t_stat: Optional[float]
    per_task_deltas: Dict[str, float] = field(default_factory=dict)
    regressions: List[Dict[str, Any]] = field(default_factory=list)
    max_regression: float = 0.0
    rollback_triggered: bool = False
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
