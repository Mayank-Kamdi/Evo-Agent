# Evo-Agent: Experimental Results & Verification Report

**Date:** 2026-12-30  
**Repository:** [Mayank-Kamdi/Evo-Agent](https://github.com/Mayank-Kamdi/Evo-Agent)  
**Authors:** Mayank Kamdi, Sahil Somyani, Nandini Dhale, Trupti Gondane  
**Faculty Guide:** Dr. Supriya Sawashere  

---

## 1. Verification Scope & Environment

All results reported in this document were produced directly by executing real environment rollouts and test suites on the local Evo-Agent implementation after final code edits—without synthetic stubs or fabricated scores.

- **Runtime:** Python `3.12.7` (`pytest 8.1.1`), Windows 11 (`NUMBA_DISABLE_JIT=1` for sandboxed Crafter execution)
- **Installed Real Benchmarks:**
  - **BALROG / Crafter (`crafter 1.8.3`, `gym 0.23.0`)**: Multi-episode open-ended survival, resource collection, and tool crafting executed through `src/benchmark/adapter.py` (`BalrogAdapter`), `BalrogEvaluator`, and `HarnessLoader` fresh-import isolation.
  - **AgentDojo (`agentdojo 0.1.35`)**: Real suite loading and dev/val/test task partitioning across `workspace`, `slack`, `banking`, and `travel`.
- **Prerequisites Not Present Locally:** Live closed-API LLM synthesis calls require replacing the placeholder key in `.env` (`OPENAI_API_KEY=sk-1234`), and BALROG BabyAI requires installing the `minigrid` package. Accordingly, no unrun BabyAI numbers are claimed below.

---

## 2. Automated Test Suite Results

| Suite | Command | Result | Coverage |
|---|---|---|---|
| Core Sanity Suite | `python run_tests.py` | **6 / 6 PASS** | Imports, `AgentState`, `GitController`, Tool registry (`17` tools), `ActionType`, `LCB` reward helpers |
| Full Pytest Suite | `python -m pytest src/react_loop/tests -v` | **74 / 74 PASSED** (`49.09s`) | Harness history (`4`), fresh-import invariance (`10`), Meta-Evolve & KG (`45`), probe Git isolation (`2`), reliability estimator / controller / paired regression gate / KG restore persistence (`13`) |

---

## 3. Real BALROG Crafter End-to-End Pipeline Benchmark

Executed via [`scripts/run_real_benchmark.py`](../scripts/run_real_benchmark.py) (`seed=42`, `max_steps_per_episode=45`, `5` episodes per dev run, `lcb_zscore=0.5`, `regression_tolerance=0.03`, total runtime `167.26s`). Artifacts are persisted in `evolution_results/real_benchmark/`.

### 3.1 Evolution Iteration Trace & Safety Gate Decisions

| Stage / Candidate | Raw Mean Prog | LCB Reward | Errors | Completeness | Consistency | Reliability $R(E)$ | Controller Decision | Paired Gate & Outcome |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **Iter 0 — Static Baseline ($H_0$)** (`cba8295a9e69`) | `0.0636` | `0.0581` | `0` | `1.000` | `0.9583` | `0.9875` | `ALLOW_EVOLUTION` | Incumbent $H_0$ committed (`d8af1d793c09`) |
| **Iter 1 — Evolved v1** (`544eceb03ad4`) | `0.0545` | `0.0500` | `0` | `1.000` | `0.9625` | `0.9887` | `ALLOW_EVOLUTION` | **VETOED & ROLLED BACK** ($\Delta = -0.0081 < 0.0000$; stochastic dip rejected) |
| **Iter 2a — Crashed Candidate** (`bf08058b2e36`) | `0.0000` | `0.0000` | `1` | `0.000` | `1.0000` | `0.0000` | `DEFER_EVOLUTION` | **VETOED & ROLLED BACK** (`NameError` crash detected) |
| **Iter 2b — Regressing Candidate** (`e0cf25891844`) | `0.0455` | `0.0455` | `0` | `1.000` | `1.0000` | `0.9022` | `ALLOW_EVOLUTION` | **VETOED & ROLLED BACK** ($\Delta = -0.0126 < 0.0000$; `Sleep`-only regression) |
| **Iter 3 — Evolved v2** (`91d7a30a4335`) | `0.1364` | `0.1239` | `0` | `1.000` | `0.8993` | `0.9101` | `ALLOW_EVOLUTION` | **ACCEPTED** ($\Delta = +0.0658$, `0` regressions; committed `070c0970a683`) |

> **Empirical Observation on Iteration 1:** Under stochastic `crafter.Env` rollouts, Evolved v1 scored `0.0500` LCB vs incumbent `0.0581` (`-0.0081`). `RegressionValidationGate` automatically vetoed promotion, restored incumbent `d8af1d793c09` via Git rollback, and recorded the negative outcome in `knowledge_graph.json` alongside Iterations 2a and 2b.

### 3.2 Paired Test-Repeat Comparison (`2` repeats × `5` episodes)

Evaluating the frozen **Static Baseline** against the final promoted **Evolved v2** (`070c0970a683`) across repeated evaluation passes:

| Harness Version | Repeat 1 | Repeat 2 | Mean Score | Absolute Gain | Relative Gain |
|---|---:|---:|---:|---:|---:|
| **Static Baseline ($H_0$)** | `0.0636` | `0.0455` | `0.0545` | — | — |
| **Evolved v2 ($H'$)** (`070c0970a683`) | `0.1091` | `0.1182` | `0.1136` | **+0.0591** | **+108.4%** |

---

## 4. Telemetry Audit & Failure-Attributed Knowledge Graph Summary

From [`evolution_results/real_benchmark/reliability_records.jsonl`](../evolution_results/real_benchmark/reliability_records.jsonl) and [`evolution_results/real_benchmark/repo/knowledge_graph.json`](../evolution_results/real_benchmark/repo/knowledge_graph.json):

- **Total Logged Audit Events:** `17` JSONL entries
  - `reliability_check`: `5`
  - `controller_decision`: `5` (`ALLOW_EVOLUTION`: `4`, `DEFER_EVOLUTION`: `1`)
  - `regression_gate`: `4` (`accepted`: `1`, `vetoed`: `3`)
  - `rollback`: `3`
- **Knowledge Graph Disk Persistence:** `2` committed nodes (`d8af1d793c09` seed at iter `0` and `070c0970a683` best at iter `3`, `last_node_iteration = 3`) and `3` `refuted_patterns` entries (`544eceb03ad4`, `bf08058b2e36`, `e0cf25891844`) verified identical on disk after `export_best_version()`.
- **Exported Best Artifact:** `evolution_results/real_benchmark/agent_code_best/` + interactive D3 graph `evolution_results/real_benchmark/evolution_graph.html`.

---

## 5. AgentDojo `0.1.35` Real Suite Verification

Verified task loading and deterministic `dev`/`val`/`test` (`dev_ratio=0.8`, `val_ratio=0.25`) partitioning across all four suites (`utility` + `security` tasks):

| Suite | Dev Tasks | Val Tasks | Test Tasks | Total Loaded |
|---|---:|---:|---:|---:|
| `workspace` | 216 | 32 | 32 | 280 |
| `slack` | 48 | 8 | 10 | 66 |
| `banking` | 54 | 9 | 12 | 75 |
| `travel` | 48 | 12 | 12 | 72 |
| **Total** | **366** | **61** | **66** | **493** |
