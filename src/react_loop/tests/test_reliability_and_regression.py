"""
Unit and integration tests for Evo-Agent's Confidence-Aware Reliability Estimator,
Evolution Controller, Paired Regression Validation Gate, Evidence Logger, and
Failure-Attributed Knowledge Graph.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

_REPO_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "src"))

from src.react_loop.agent import GodelAgent, GodelAgentConfig  # noqa: E402
from src.react_loop.knowledge_graph import (  # noqa: E402
    EvolutionKnowledgeGraph,
    classify_failure_attribution,
)
from src.react_loop.reliability import (  # noqa: E402
    ConfidenceAwareController,
    ControllerDecision,
    EvidenceLogger,
    FeedbackReliabilityEstimator,
    RegressionValidationGate,
    jackknife_stats,
)
from src.react_loop.state import IterationSummary  # noqa: E402


def _make_balrog_metrics(task_scores: dict, errors: int = 0) -> dict:
    """Build realistic BALROG-style metrics from {task_id: [ep_scores]}."""
    task_results = []
    for tid, eps in task_scores.items():
        avg_p = sum(eps) / len(eps) if eps else 0.0
        task_results.append({
            "task_id": tid,
            "success": avg_p >= 1.0,
            "metadata": {
                "avg_progression": avg_p,
                "lcb_progression": avg_p,
                "episode_progressions": list(eps),
                "num_episodes": len(eps),
                "total_episodes": len(eps),
                "execution_error": "NameError: bad_symbol" if errors > 0 else None,
            },
        })
    return {
        "benchmark": "balrog",
        "reward": sum(
            (sum(v) / len(v) if v else 0.0) for v in task_scores.values()
        ) / max(1, len(task_scores)),
        "execution_errors": errors,
        "total_tasks": len(task_results),
        "task_results": task_results,
    }


class TestReliabilityEstimatorAndController(unittest.TestCase):
    """Test R(E) computation, jackknife stats, hash verification, and policy gating."""

    def setUp(self):
        self.estimator = FeedbackReliabilityEstimator()
        self.controller = ConfidenceAwareController()

    def test_high_confidence_pass_allows_evolution(self):
        metrics = _make_balrog_metrics({
            "crafter/default": [0.82, 0.80, 0.84, 0.81, 0.83],
        })
        ev, res = self.estimator.evaluate_metrics(
            metrics, code_hash="abc123", disk_code_hash="abc123", eval_mode="dev"
        )
        policy = self.controller.decide(res, ev)

        self.assertTrue(res.hash_verified)
        self.assertAlmostEqual(res.completeness, 1.0)
        self.assertGreaterEqual(res.reliability_score, 0.85)
        self.assertFalse(res.variance_flag)
        self.assertEqual(policy.decision, ControllerDecision.ALLOW_EVOLUTION)
        self.assertTrue(policy.allow_commit)

    def test_hash_mismatch_defers_evolution(self):
        metrics = _make_balrog_metrics({"crafter/default": [0.80, 0.80, 0.80]})
        ev, res = self.estimator.evaluate_metrics(
            metrics, code_hash="hash_a", disk_code_hash="hash_b"
        )
        policy = self.controller.decide(res, ev)

        self.assertFalse(res.hash_verified)
        self.assertLessEqual(res.reliability_score, 0.25)
        self.assertEqual(policy.decision, ControllerDecision.DEFER_EVOLUTION)
        self.assertFalse(policy.allow_commit)

    def test_crash_execution_errors_defers_evolution(self):
        metrics = _make_balrog_metrics({"crafter/default": [0.0, 0.0, 0.0]}, errors=1)
        ev, res = self.estimator.evaluate_metrics(
            metrics, code_hash="abc", disk_code_hash="abc"
        )
        policy = self.controller.decide(res, ev)

        self.assertLessEqual(res.reliability_score, 0.40)
        self.assertEqual(policy.decision, ControllerDecision.DEFER_EVOLUTION)
        self.assertFalse(policy.allow_mutation)

    def test_high_variance_fluke_requests_more_evidence(self):
        metrics = _make_balrog_metrics({
            "babyai/boss": [1.0, 0.0, 1.0, 0.0, 0.2],
        })
        ev, res = self.estimator.evaluate_metrics(
            metrics, code_hash="abc", disk_code_hash="abc"
        )
        policy0 = self.controller.decide(res, ev, retry_count=0)
        policy1 = self.controller.decide(res, ev, retry_count=1)

        self.assertTrue(res.variance_flag)
        self.assertGreater(res.jackknife_se, 0.1)
        self.assertEqual(policy0.decision, ControllerDecision.REQUEST_MORE_EVIDENCE)
        self.assertGreater(policy0.recommended_extra_samples, 0)
        self.assertEqual(policy1.decision, ControllerDecision.DEFER_EVOLUTION)

    def test_deterministic_cross_task_diversity_does_not_penalize_consistency(self):
        """Task A consistently 1.0 and Task B consistently 0.0 has zero within-task noise."""
        metrics = {
            "total_tasks": 2,
            "execution_errors": 0,
            "task_results": [
                {"task_id": "t1", "success": True, "metadata": {}},
                {"task_id": "t2", "success": False, "metadata": {}},
            ],
        }
        ev, res = self.estimator.evaluate_metrics(
            metrics, code_hash="h1", disk_code_hash="h1"
        )
        self.assertFalse(res.variance_flag)
        self.assertGreaterEqual(res.reliability_score, 0.90)

    def test_jackknife_and_brier_calibration(self):
        se, lev = jackknife_stats([0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertGreater(se, 0.15)
        self.assertGreater(lev, 0.04)

        brier1 = self.estimator.update_calibration(0.9, 1.0)
        brier2 = self.estimator.update_calibration(0.9, 0.0)
        self.assertAlmostEqual(brier1, 0.01, places=5)
        self.assertGreater(brier2, brier1)


class TestRegressionGateAndKnowledgeGraph(unittest.TestCase):
    """Test paired incumbent-vs-candidate validation, JSONL logging, and failure KG."""

    def test_paired_regression_vetoes_regression_on_shared_task(self):
        gate = RegressionValidationGate(regression_tolerance=0.05)
        inc = _make_balrog_metrics({
            "t1": [0.80, 0.80],
            "t2": [0.80, 0.80],
        })
        cand = _make_balrog_metrics({
            "t1": [1.00, 1.00],  # +0.20 gain
            "t2": [0.20, 0.20],  # -0.60 regression!
        })
        res = gate.compare_task_metrics(cand, inc, candidate_hash="cand1", incumbent_hash="inc0")

        self.assertFalse(res.accepted)
        self.assertTrue(res.rollback_triggered)
        self.assertEqual(len(res.regressions), 1)
        self.assertEqual(res.regressions[0]["task_id"], "t2")
        self.assertLess(res.delta_mean, 0.0)

    def test_paired_validation_accepts_uniform_improvement(self):
        gate = RegressionValidationGate(regression_tolerance=0.05)
        inc = _make_balrog_metrics({"t1": [0.40, 0.40], "t2": [0.50, 0.50]})
        cand = _make_balrog_metrics({"t1": [0.75, 0.75], "t2": [0.65, 0.65]})
        res = gate.compare_task_metrics(cand, inc, candidate_hash="cand2", incumbent_hash="inc0")

        self.assertTrue(res.accepted)
        self.assertFalse(res.rollback_triggered)
        self.assertEqual(res.regressions, [])
        self.assertGreater(res.delta_mean, 0.20)
        self.assertIsNotNone(res.paired_t_stat)

    def test_paired_callback_invoked_when_tasks_do_not_overlap(self):
        gate = RegressionValidationGate(regression_tolerance=0.05)
        inc = _make_balrog_metrics({"t_fixed_1": [0.80, 0.80]})
        cand_initial = _make_balrog_metrics({"t_other": [0.90, 0.90]})
        called_with = []

        def paired_cb(task_ids):
            called_with.append(list(task_ids))
            return _make_balrog_metrics({"t_fixed_1": [0.85, 0.85]})

        res = gate.validate_candidate(
            cand_initial, inc, paired_evaluator=paired_cb
        )
        self.assertEqual(called_with, [["t_fixed_1"]])
        self.assertTrue(res.accepted)
        self.assertEqual(res.shared_task_count, 1)

    def test_failure_kg_attribution_and_refuted_query(self):
        cat, _ = classify_failure_attribution(execution_errors=1, error_text="NameError: x")
        self.assertEqual(cat, "harness_syntax_or_crash")

        tmp = tempfile.mkdtemp(prefix="evo_kg_")
        try:
            git_mock = Mock()
            git_mock.get_file_at_commit.return_value = "pass"
            kg = EvolutionKnowledgeGraph(
                agent_code_dir=tmp, git_controller=git_mock, call_llm=None, log=lambda *a: None
            )
            kg.record_negative_feedback(
                iteration=2,
                pattern="greedy_retry_loop",
                category="regression_veto",
                reason="Candidate regressed task #4 from 0.800 -> 0.200",
                code_hash="badhash1234",
                reward=0.20,
            )
            hits = kg.query_refuted("retry_loop")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["category"], "regression_veto")
            prompt_block = kg.render_negative_feedback_for_prompt()
            self.assertIn("greedy_retry_loop", prompt_block)
            self.assertIn("regression_veto", prompt_block)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_evidence_logger_roundtrip(self):
        tmp = tempfile.mkdtemp(prefix="evo_log_")
        try:
            logger = EvidenceLogger(tmp)
            logger.log_event("controller_decision", {"decision": "ALLOW_EVOLUTION"})
            logger.log_event("regression_gate", {"accepted": False, "rollback_triggered": True})
            summary = logger.summarize()
            self.assertEqual(summary["total_records"], 2)
            self.assertEqual(summary["regression_vetoed"], 1)
            self.assertEqual(summary["rollbacks_triggered"], 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestCommitGateEndToEndRollback(unittest.TestCase):
    """End-to-end test: GodelAgent + EvolveHelper vetoes regressing candidate and rolls back Git."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="evo_e2e_")
        self.init_dir = os.path.join(self.root, "init_harness")
        self.out_dir = os.path.join(self.root, "out")
        os.makedirs(self.init_dir, exist_ok=True)
        with open(os.path.join(self.init_dir, "__init__.py"), "w", encoding="utf-8") as f:
            f.write("")
        with open(os.path.join(self.init_dir, "harness.py"), "w", encoding="utf-8") as f:
            f.write("VERSION = 'incumbent_v0'\n\ndef using_harness(agent, obs):\n    return 'Noop'\n")
        with open(os.path.join(self.init_dir, "BOOTSTRAP.md"), "w", encoding="utf-8") as f:
            f.write("## Lesson\n[Iter 0|conf=0.80] Initial baseline.\n")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_commit_iteration_vetoes_regression_and_restores_incumbent(self):
        cfg = GodelAgentConfig(
            godel_harness_init_path=self.init_dir,
            output_dir=self.out_dir,
            meta_evolve_enabled=False,
            meta_evolve_kg_enabled=True,
            reliability_enabled=True,
            regression_gate_enabled=True,
            regression_tolerance=0.05,
            verbose=False,
        )
        agent = GodelAgent(
            repo_path=os.path.join(self.out_dir, "repo"),
            llm_client=Mock(),
            goal="Improve without regressing",
            config=cfg,
            logging=lambda *a, **k: None,
        )
        agent._incumbent_hash = agent.git_controller.get_current_commit()
        agent._incumbent_metrics = _make_balrog_metrics({"task_a": [0.80, 0.80], "task_b": [0.80, 0.80]})

        agent.iteration = 1
        agent.iter_helper.reset_for_iteration()
        parent_head = agent.state.parent_commit

        # Mutate harness into a regressing candidate
        harness_path = os.path.join(agent.agent_code_dir, "harness.py")
        with open(harness_path, "w", encoding="utf-8") as f:
            f.write("VERSION = 'regressing_candidate'\n\ndef using_harness(agent, obs):\n    return 'Do'\n")

        cand_hash, cand_snap = agent.action_executor._compute_code_hash(return_contents=True)
        agent.state.code_snapshots[cand_hash] = cand_snap
        cand_metrics = _make_balrog_metrics({"task_a": [0.95, 0.95], "task_b": [0.10, 0.10]})
        agent.state.evaluation_snapshots.append([cand_hash, 0.525, "dev", 0, ["harness.py"], []])
        agent.state.store_hash_metrics(cand_hash, cand_metrics)
        agent.state.update_reward(0.525, eval_mode="dev")

        summary = IterationSummary(iteration=1, reward=0.525, summary_text="Tried Do strategy")
        agent.iter_helper.commit_iteration(
            summary=summary,
            chosen_hashes=[{"code_hash": cand_hash, "description": "Aggressive Do rewrite"}],
        )

        # Verify commit was vetoed and working tree rolled back to incumbent v0
        self.assertEqual(agent.git_controller.get_current_commit(), parent_head)
        self.assertIn("incumbent_v0", open(harness_path, encoding="utf-8").read())
        ev_summary = agent._evidence_logger.summarize()
        self.assertEqual(ev_summary["regression_vetoed"], 1)
        self.assertEqual(ev_summary["rollbacks_triggered"], 1)
        refuted = agent._knowledge_graph.query_refuted("harness.py")
        self.assertGreaterEqual(len(refuted), 1)
        boot_txt = open(os.path.join(agent.agent_code_dir, "BOOTSTRAP.md"), encoding="utf-8").read()
        self.assertIn("Regression Gate Veto", boot_txt)

    def test_restore_head_preserves_knowledge_graph_on_disk(self):
        from src.react_loop import seed_selection, submit_best

        cfg = GodelAgentConfig(
            godel_harness_init_path=self.init_dir,
            output_dir=self.out_dir,
            meta_evolve_enabled=False,
            meta_evolve_kg_enabled=True,
            reliability_enabled=True,
            regression_gate_enabled=True,
            verbose=False,
        )
        agent = GodelAgent(
            repo_path=os.path.join(self.out_dir, "repo_kg_sync"),
            llm_client=Mock(),
            goal="Verify KG persists across _restore_head",
            config=cfg,
            logging=lambda *a, **k: None,
        )
        head = agent.git_controller.get_current_commit()
        agent._knowledge_graph.add_node(
            iteration=1,
            git_hash="deadbeef1234567890",
            parent_hash=head,
            reward=0.42,
            summary_text="Uncommitted post-commit KG update",
            skip_save=False,
        )
        submit_best._restore_head(agent, head, accept=False)
        disk_after_submit = json.loads(
            open(agent._knowledge_graph.storage_path, encoding="utf-8").read()
        )
        self.assertIn("deadbeef1234567890", disk_after_submit["nodes"])

        seed_selection._restore_head(agent, head)
        disk_after_seed = json.loads(
            open(agent._knowledge_graph.storage_path, encoding="utf-8").read()
        )
        self.assertIn("deadbeef1234567890", disk_after_seed["nodes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
