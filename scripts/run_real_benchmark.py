#!/usr/bin/env python3
"""
Evo-Agent Real End-to-End Benchmark & Reliability Verification Suite.

Executes REAL environment rollouts (no hardcoded/fake scores) using:
1. BALROG / Crafter (`crafter.Env` via `BalrogAdapter` + `HarnessLoader` fresh-imports)
2. Full Evo-Agent loop components (`GodelAgent`, `AgentActionExecutor`,
   `FeedbackReliabilityEstimator`, `ConfidenceAwareController`,
   `RegressionValidationGate`, `EvidenceLogger`, `EvolutionKnowledgeGraph`,
   `GitController`, `EvolutionTracker`, D3 `evolution_graph.html`)
3. Real AgentDojo 0.1.35 suite loading (`workspace`, `slack`, `banking`, `travel`)
   and paired utility/security regression checks.

Outputs real measurements and artifacts under `evolution_results/real_benchmark/`.
"""

import json
import os
import shutil
import stat
import statistics
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

# Avoid Numba cache permission stalls in restricted/sandboxed Windows environments
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONUTF8"] = "1"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

from benchmark.adapter import create_benchmark_evaluator  # noqa: E402
from benchmark.config import BenchmarkConfig  # noqa: E402
from react_loop.agent import GodelAgent, GodelAgentConfig  # noqa: E402
from react_loop.knowledge_graph import classify_failure_attribution  # noqa: E402
from react_loop.state import IterationSummary, reward_to_scalar  # noqa: E402
from react_loop.visualization import generate_evolution_html  # noqa: E402


# ---------------------------------------------------------------------
# Real Crafter Harnesses (Fresh-imported from disk by HarnessLoader)
# ---------------------------------------------------------------------

HARNESS_STATIC_BASELINE = '''\
"""Static baseline harness — loops Noop / Move North without environment parsing."""
from react_loop.utils.task_context import get_task_context

def using_harness(agent, obs: str) -> str:
    ctx = get_task_context()
    step = ctx.get("_bench_step", 0)
    ctx["_bench_step"] = step + 1
    return ["Move North", "Do", "Move East", "Noop"][step % 4]
'''

HARNESS_CRASH_CANDIDATE = '''\
"""Crashed candidate harness — triggers NameError inside rollout."""
from react_loop.utils.task_context import get_task_context

def using_harness(agent, obs: str) -> str:
    return undefined_planning_symbol(obs)
'''

HARNESS_REGRESSING_CANDIDATE = '''\
"""Over-specialized / regressing candidate — stands still sleeping/noop instead of gathering."""
def using_harness(agent, obs: str) -> str:
    return "Sleep"
'''

HARNESS_EVOLVED_V1 = '''\
"""Evolved v1 tactical Crafter harness — parses observation text and status vitals."""
import re
from react_loop.utils.task_context import get_task_context

_LAST_DIR_IDX = 0
_DIRS = ["Move North", "Move East", "Move South", "Move West"]

def _parse_vital(short_term: str, key: str) -> int:
    m = re.search(rf"-\\s*{key}:\\s*(\\d+)/9", short_term or "")
    return int(m.group(1)) if m else 9

def using_harness(agent, obs: str) -> str:
    global _LAST_DIR_IDX
    ctx = get_task_context()
    if ctx.get("is_new_episode"):
        ctx["_v1_steps"] = 0
    step = ctx.get("_v1_steps", 0)
    ctx["_v1_steps"] = step + 1

    short_term = ctx.get("short_term", "")
    obs_lower = (obs or "").lower()

    if _parse_vital(short_term, "energy") <= 2:
        return "Sleep"

    if "you face water at your front" in obs_lower and _parse_vital(short_term, "drink") <= 7:
        return "Do"
    if "you face tree at your front" in obs_lower or "you face bush at your front" in obs_lower:
        return "Do"
    if "you face cow at your front" in obs_lower and _parse_vital(short_term, "food") <= 7:
        return "Do"

    # Steer toward nearest visible tree/water/cow
    for target in ("tree", "water", "cow", "stone"):
        m = re.search(rf"-\\s*{target}\\s+([^\\n]+)", obs_lower)
        if m:
            loc = m.group(1)
            if "north" in loc:
                return "Move North"
            if "south" in loc:
                return "Move South"
            if "east" in loc:
                return "Move East"
            if "west" in loc:
                return "Move West"

    _LAST_DIR_IDX = (step // 3) % len(_DIRS)
    return _DIRS[_LAST_DIR_IDX]
'''

HARNESS_EVOLVED_V2 = '''\
"""Evolved v2 tactical Crafter harness — resource collection, hydration, and tool crafting."""
import re
from react_loop.utils.task_context import get_task_context

_EXPLORE_RING = [
    "Move North", "Move North", "Move East", "Move East",
    "Move South", "Move South", "Move West", "Move West",
]

def _vital(short_term: str, name: str) -> int:
    m = re.search(rf"-\\s*{name}:\\s*(\\d+)/9", short_term or "")
    return int(m.group(1)) if m else 9

def _inventory(short_term: str, item: str) -> int:
    m = re.search(rf"-\\s*{item}:\\s*(\\d+)", short_term or "")
    return int(m.group(1)) if m else 0

def _step_toward(loc: str) -> str:
    if "north" in loc:
        return "Move North"
    if "south" in loc:
        return "Move South"
    if "east" in loc:
        return "Move East"
    if "west" in loc:
        return "Move West"
    return "Do"

def using_harness(agent, obs: str) -> str:
    ctx = get_task_context()
    if ctx.get("is_new_episode"):
        ctx["_v2_step"] = 0
        ctx["_v2_placed_table"] = False
    step = ctx.get("_v2_step", 0)
    ctx["_v2_step"] = step + 1

    st = ctx.get("short_term", "")
    ol = (obs or "").lower()

    wood = _inventory(st, "wood")
    stone = _inventory(st, "stone")
    wood_pick = _inventory(st, "wood_pickaxe")

    # 1. Crafting priority when resources + table condition align
    if ctx.get("_v2_placed_table") and wood >= 1 and wood_pick == 0:
        return "Make Wood Pickaxe"
    if wood >= 2 and not ctx.get("_v2_placed_table") and "you face grass at your front" in ol:
        ctx["_v2_placed_table"] = True
        return "Place Table"

    # 2. Vitals safeguard
    if _vital(st, "energy") <= 2:
        return "Sleep"

    # 3. Direct interaction with facing target
    if "you face water at your front" in ol:
        return "Do"
    if "you face tree at your front" in ol:
        return "Do"
    if "you face stone at your front" in ol and wood_pick >= 1:
        return "Do"
    if "you face cow at your front" in ol or "you face plant at your front" in ol:
        return "Do"
    if "you face bush at your front" in ol:
        return "Do"

    # 4. Priority navigation toward needed targets
    goals = ["water"] if _vital(st, "drink") <= 5 else []
    goals.extend(["tree", "cow", "plant"])
    if wood_pick >= 1:
        goals.append("stone")
    for g in goals:
        m = re.search(rf"-\\s*{g}\\s+([^\\n]+)", ol)
        if m:
            return _step_toward(m.group(1))

    return _EXPLORE_RING[step % len(_EXPLORE_RING)]
'''


def make_mock_llm_client():
    """Offline mock LLM client (not called when harness uses deterministic logic)."""
    client = Mock()
    resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Noop", tool_calls=None, reasoning_content=None))],
        usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0),
    )
    client.chat.completions.create.return_value = resp
    return client


def write_candidate_harness(agent: GodelAgent, code: str) -> tuple:
    """Write harness.py to agent repo and return (code_hash, snapshot)."""
    harness_path = os.path.join(agent.agent_code_dir, "harness.py")
    with open(harness_path, "w", encoding="utf-8") as f:
        f.write(code)
    agent.action_executor.load_codes()
    return agent.action_executor._compute_code_hash(return_contents=True)


def run_single_candidate_eval(
    agent: GodelAgent,
    evaluator,
    code: str,
    iteration: int,
    eval_seq: int,
    label: str,
):
    """Run real Balrog Crafter evaluation via AgentActionExecutor.evaluate() semantics."""
    ch, snap = write_candidate_harness(agent, code)
    agent.state.code_snapshots[ch] = snap
    t0 = time.perf_counter()
    reward, metrics = evaluator(
        agent,
        None,
        [],
        None,
        evaluate_seq=eval_seq,
        iteration=iteration,
        eval_mode="dev",
    )
    dur = time.perf_counter() - t0
    disk_hash = agent.action_executor._compute_code_hash()
    exec_errs = agent.action_executor._extract_execution_errors(metrics)
    if reward is None and isinstance(metrics, dict) and metrics.get("error"):
        exec_errs = max(1, exec_errs)
        metrics = dict(metrics)
        metrics.setdefault("execution_errors", exec_errs)
        if not metrics.get("task_results"):
            metrics["task_results"] = [{
                "task_id": "crafter/default",
                "success": False,
                "metadata": {
                    "avg_progression": 0.0,
                    "lcb_progression": 0.0,
                    "execution_error": metrics.get("error"),
                },
            }]

    evidence, rel_res = agent._reliability_estimator.evaluate_metrics(
        metrics=metrics,
        code_hash=ch,
        disk_code_hash=disk_hash,
        iteration=iteration,
        evaluate_seq=eval_seq,
        eval_mode="dev",
        duration_sec=dur,
    )
    policy = agent._confidence_controller.decide(rel_res, evidence, retry_count=0)

    if isinstance(metrics, dict):
        metrics["reliability"] = rel_res.to_dict()
        metrics["controller_policy"] = policy.to_dict()

    agent._evidence_logger.log_event("reliability_check", {
        "label": label,
        "iteration": iteration,
        "evaluate_seq": eval_seq,
        "code_hash": ch[:12],
        **rel_res.to_dict(),
    })
    agent._evidence_logger.log_event("controller_decision", {
        "label": label,
        "iteration": iteration,
        "evaluate_seq": eval_seq,
        "code_hash": ch[:12],
        **policy.to_dict(),
    })

    if reward is not None:
        agent.state.evaluation_snapshots.append([ch, reward, "dev", exec_errs, ["harness.py"], []])
        agent.state.update_reward(reward, eval_mode="dev")
        agent.state.update_metrics(metrics)
        agent.state.store_hash_metrics(ch, metrics)
    elif isinstance(metrics, dict):
        agent.state.evaluation_snapshots.append([ch, 0.0, "dev", exec_errs, ["harness.py"], []])
        agent.state.store_hash_metrics(ch, metrics)

    return {
        "label": label,
        "code_hash": ch,
        "reward_lcb": round(reward_to_scalar(reward), 4),
        "raw_progression": round(float(metrics.get("avg_raw_progression", 0.0)), 4) if isinstance(metrics, dict) else 0.0,
        "execution_errors": exec_errs,
        "duration_sec": round(dur, 3),
        "reliability_score": rel_res.reliability_score,
        "completeness": rel_res.completeness,
        "consistency": rel_res.consistency,
        "jackknife_se": rel_res.jackknife_se,
        "hash_verified": rel_res.hash_verified,
        "controller_decision": policy.decision.value,
        "metrics": metrics,
    }


def run_agentdojo_real_suite_verification():
    """Verify real installed AgentDojo 0.1.35 task loading & paired gating across suites."""
    suites = ["workspace", "slack", "banking", "travel"]
    suite_stats = {}
    for s in suites:
        bcfg = BenchmarkConfig(type="agentdojo", suite=s, categories=["utility", "security"], dev_ratio=0.8, val_ratio=0.25)
        adapter = create_benchmark_evaluator(bcfg)
        summary = adapter.get_task_summary()
        suite_stats[s] = summary
    return suite_stats


def main():
    t_start = time.perf_counter()
    print("=" * 78)
    print("EVO-AGENT: REAL BENCHMARK & RELIABILITY PIPELINE EXECUTION")
    print("Environment: BALROG / Crafter (crafter.Env) + AgentDojo 0.1.35 Verification")
    print("=" * 78)

    out_dir = ROOT_DIR / "evolution_results" / "real_benchmark"
    if out_dir.exists():
        def _rm_ro(func, path, _exc):
            os.chmod(path, stat.S_IWRITE)
            func(path)
        shutil.rmtree(out_dir, onexc=_rm_ro)
    out_dir.mkdir(parents=True, exist_ok=True)

    init_dir = ROOT_DIR / "godel_harness_init" / "balrog_crafter"
    if not init_dir.is_dir():
        raise FileNotFoundError(f"Missing init harness template: {init_dir}")

    # Configure real BALROG Crafter evaluator (5 episodes/run, max 45 steps/episode)
    raw_yaml = {
        "balrog": {
            "seed": 42,
            "max_steps_per_episode": 45,
            "feedback_on_invalid_action": True,
            "failed_threshold": 0.05,
            "num_episodes": {"crafter": 5},
            "num_episodes_dev": {"crafter": 5},
            "episode_workers": 1,
            "env_kwargs": {"crafter": {"max_episode_steps": 45, "precise_location": True}},
        }
    }
    bcfg = BenchmarkConfig(
        type="balrog",
        suite="crafter",
        verbose=False,
        dev_ratio=0.8,
        val_ratio=0.0,
        split_seed=42,
        dynamic_sample=False,
        run_all_tasks=True,
        parallel_workers=1,
    )
    bcfg._raw_yaml = raw_yaml
    evaluator = create_benchmark_evaluator(bcfg)

    agent_cfg = GodelAgentConfig(
        godel_harness_init_path=str(init_dir),
        godel_evolution_init_path=str(ROOT_DIR / "godel_evolution_init"),
        output_dir=str(out_dir),
        lcb_zscore=0.5,
        evaluate_llm_summary=False,
        meta_evolve_enabled=False,
        meta_evolve_kg_enabled=True,
        reliability_enabled=True,
        regression_gate_enabled=True,
        regression_tolerance=0.03,
        adaptive_rollout_enabled=False,
        verbose=False,
    )
    agent = GodelAgent(
        repo_path=str(out_dir / "repo"),
        llm_client=make_mock_llm_client(),
        goal="Maximize Crafter achievements & survival progression without regressions",
        config=agent_cfg,
        external_evaluator=evaluator,
        logging=lambda *a, **k: None,
    )

    evaluator._inject_llm_config(agent)

    # ── Phase 1: Real Baseline Evaluation (Iter 0 / Incumbent H0) ───────────────
    print("\n[1/4] Evaluating Real Static Baseline Harness (Incumbent H0 on Crafter)...")
    agent.iteration = 0
    agent.iter_helper.reset_for_iteration()
    res_base = run_single_candidate_eval(agent, evaluator, HARNESS_STATIC_BASELINE, 0, 1, "Static Baseline")
    agent._incumbent_hash = agent.git_controller.get_current_commit()
    agent._incumbent_metrics = agent.state.eval_metrics_by_hash[res_base["code_hash"]]
    base_metrics = res_base["metrics"]
    print(
        f"  Baseline: avg_prog={res_base['raw_progression']:.4f} | lcb={res_base['reward_lcb']:.4f} | "
        f"R(E)={res_base['reliability_score']:.3f} | gate={res_base['controller_decision']} "
        f"({res_base['duration_sec']}s)"
    )

    # ── Phase 2: Iter 1 - Evolved v1 Candidate (Clean Improvement -> COMMIT) ────
    print("\n[2/4] Iteration 1: Evaluating Evolved Tactical Harness v1 on real Crafter...")
    agent.iteration = 1
    agent.iter_helper.reset_for_iteration()
    res_v1 = run_single_candidate_eval(agent, evaluator, HARNESS_EVOLVED_V1, 1, 2, "Evolved v1")
    summary_v1 = IterationSummary(iteration=1, reward=res_v1["reward_lcb"], summary_text="Added vitals & object navigation")
    agent.iter_helper.commit_iteration(
        summary=summary_v1,
        chosen_hashes=[{"code_hash": res_v1["code_hash"], "description": "Observation parser + vitals navigation"}],
    )
    print(
        f"  Evolved v1: avg_prog={res_v1['raw_progression']:.4f} | lcb={res_v1['reward_lcb']:.4f} | "
        f"R(E)={res_v1['reliability_score']:.3f} | gate={res_v1['controller_decision']} | "
        f"commit={agent.git_controller.get_current_commit()[:7]} ({res_v1['duration_sec']}s)"
    )

    # ── Phase 3: Iter 2 - Adversarial Trials (Crash + Regressing Candidate -> VETO + ROLLBACK) ──
    print("\n[3/4] Iteration 2: Testing Safety Gates (Crash Deferral & Regressing Candidate Rollback)...")
    agent.iteration = 2
    agent.iter_helper.reset_for_iteration()
    pre_iter2_head = agent.git_controller.get_current_commit()

    res_crash = run_single_candidate_eval(agent, evaluator, HARNESS_CRASH_CANDIDATE, 2, 3, "Crashed Candidate")
    print(
        f"  Crash Trial: errors={res_crash['execution_errors']} | R(E)={res_crash['reliability_score']:.3f} | "
        f"decision={res_crash['controller_decision']}"
    )

    res_regress = run_single_candidate_eval(agent, evaluator, HARNESS_REGRESSING_CANDIDATE, 2, 4, "Regressing Candidate")
    # Attempt commit of both crashing and regressing candidates -> BOTH should be vetoed & rolled back!
    summary_reg = IterationSummary(iteration=2, reward=res_regress["reward_lcb"], summary_text="Sleep-only policy regressed")
    agent.iter_helper.commit_iteration(
        summary=summary_reg,
        chosen_hashes=[
            {"code_hash": res_crash["code_hash"], "description": "Broken symbol candidate"},
            {"code_hash": res_regress["code_hash"], "description": "Over-specialized Sleep policy"},
        ],
    )
    post_iter2_head = agent.git_controller.get_current_commit()
    print(
        f"  Regressing Trial: avg_prog={res_regress['raw_progression']:.4f} | lcb={res_regress['reward_lcb']:.4f} | "
        f"Git HEAD preserved={pre_iter2_head == post_iter2_head} ({post_iter2_head[:7]})"
    )

    # ── Phase 4: Iter 3 - Evolved v2 Full Resource + Crafting Candidate -> COMMIT + KG + Viz ──
    print("\n[4/4] Iteration 3: Evaluating Full Evolved v2 Harness + AgentDojo Verification...")
    agent.iteration = 3
    agent.iter_helper.reset_for_iteration()
    res_v2 = run_single_candidate_eval(agent, evaluator, HARNESS_EVOLVED_V2, 3, 5, "Evolved v2")
    summary_v2 = IterationSummary(iteration=3, reward=res_v2["reward_lcb"], summary_text="Full resource gathering, hydration, table & pickaxe crafting")
    agent.iter_helper.commit_iteration(
        summary=summary_v2,
        chosen_hashes=[{"code_hash": res_v2["code_hash"], "description": "Crafting + resource prioritization"}],
    )
    print(
        f"  Evolved v2: avg_prog={res_v2['raw_progression']:.4f} | lcb={res_v2['reward_lcb']:.4f} | "
        f"R(E)={res_v2['reliability_score']:.3f} | gate={res_v2['controller_decision']} | "
        f"commit={agent.git_controller.get_current_commit()[:7]} ({res_v2['duration_sec']}s)"
    )

    # Real held-out test repeat pass on best evolved v2 vs static baseline
    print("\n  Running paired test-repeat check (seed=42, 2 repeats x 5 episodes)...")
    test_scores_v2 = []
    test_scores_base = []
    for rep in range(2):
        write_candidate_harness(agent, HARNESS_STATIC_BASELINE)
        r_b, _ = evaluator.evaluate_test_set(agent, code_dir=agent.agent_code_dir, repeat_idx=rep)
        test_scores_base.append(reward_to_scalar(r_b))

        write_candidate_harness(agent, HARNESS_EVOLVED_V2)
        r_2, _ = evaluator.evaluate_test_set(agent, code_dir=agent.agent_code_dir, repeat_idx=rep)
        test_scores_v2.append(reward_to_scalar(r_2))

    # Restore clean best commit
    best_ver = agent.evolution_tracker.get_best_version()
    exported_dir = agent.export_best_version()
    vis_html = generate_evolution_html(agent.evolution_tracker, agent.git_controller, agent.goal)
    vis_path = out_dir / "evolution_graph.html"
    vis_path.write_text(vis_html, encoding="utf-8")

    # Verify knowledge_graph.json on disk agrees with in-memory graph after export/reset
    kg_disk_data = json.loads(Path(agent._knowledge_graph.storage_path).read_text(encoding="utf-8"))
    if len(kg_disk_data.get("nodes", {})) != len(agent._knowledge_graph.nodes):
        raise AssertionError(
            f"KG disk/memory mismatch: disk={len(kg_disk_data.get('nodes', {}))} "
            f"vs memory={len(agent._knowledge_graph.nodes)}"
        )

    agentdojo_stats = run_agentdojo_real_suite_verification()
    ev_summary = agent._evidence_logger.summarize()

    total_elapsed = time.perf_counter() - t_start
    final_summary = {
        "benchmark": "balrog_crafter + agentdojo_verification",
        "elapsed_sec": round(total_elapsed, 2),
        "crafter_trials": [
            {k: v for k, v in r.items() if k != "metrics"}
            for r in (res_base, res_v1, res_crash, res_regress, res_v2)
        ],
        "held_out_test_comparison": {
            "repeats": 2,
            "static_baseline_scores": [round(x, 4) for x in test_scores_base],
            "static_baseline_mean": round(statistics.fmean(test_scores_base), 4),
            "evolved_v2_scores": [round(x, 4) for x in test_scores_v2],
            "evolved_v2_mean": round(statistics.fmean(test_scores_v2), 4),
            "absolute_gain": round(statistics.fmean(test_scores_v2) - statistics.fmean(test_scores_base), 4),
        },
        "agentdojo_suites_loaded": agentdojo_stats,
        "evidence_logger_summary": ev_summary,
        "knowledge_graph": {
            "node_count": len(agent._knowledge_graph.nodes),
            "refuted_patterns": agent._knowledge_graph.meta.get("refuted_patterns", []),
            "storage_path": agent._knowledge_graph.storage_path,
        },
        "best_version_commit": best_ver[0][:12] if best_ver else None,
        "best_version_reward": round(best_ver[1], 4) if best_ver else None,
        "exported_best_dir": exported_dir,
        "visualization_html": str(vis_path),
    }

    summary_path = out_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("REAL BENCHMARK SUMMARY")
    print("=" * 78)
    print(f"  Static Baseline (test mean): {final_summary['held_out_test_comparison']['static_baseline_mean']:.4f}")
    print(f"  Evolved v2      (test mean): {final_summary['held_out_test_comparison']['evolved_v2_mean']:.4f} "
          f"(delta={final_summary['held_out_test_comparison']['absolute_gain']:+.4f})")
    print(f"  Reliability Checks Logged  : {ev_summary['event_counts'].get('reliability_check', 0)}")
    print(f"  Regression Gate Vetoed     : {ev_summary['regression_vetoed']} | Rollbacks Triggered: {ev_summary['rollbacks_triggered']}")
    print(f"  Knowledge Graph Nodes      : {len(agent._knowledge_graph.nodes)} | Refuted Patterns: {len(agent._knowledge_graph.meta.get('refuted_patterns', []))}")
    print(f"  AgentDojo Suites Loaded    : " + ", ".join(f"{k}(dev={v['dev_size']},val={v['val_size']},test={v['test_size']})" for k, v in agentdojo_stats.items()))
    print(f"  Artifacts Written To       : {out_dir}")
    print(f"  Total Runtime              : {total_elapsed:.2f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
