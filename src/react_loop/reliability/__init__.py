"""
Evo-Agent Reliability, Confidence Control, and Regression-Aware Validation package.
"""

from .controller import ConfidenceAwareController
from .estimator import FeedbackReliabilityEstimator, extract_task_score, jackknife_stats
from .logger import EvidenceLogger
from .models import (
    ControllerDecision,
    ControllerPolicyResult,
    RegressionResult,
    ReliabilityEvidence,
    ReliabilityResult,
)
from .regression_gate import RegressionValidationGate

__all__ = [
    "ControllerDecision",
    "ControllerPolicyResult",
    "ConfidenceAwareController",
    "EvidenceLogger",
    "FeedbackReliabilityEstimator",
    "RegressionResult",
    "RegressionValidationGate",
    "ReliabilityEvidence",
    "ReliabilityResult",
    "extract_task_score",
    "jackknife_stats",
]
