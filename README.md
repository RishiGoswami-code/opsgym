<div align="center">

# opsgym

**Procedural operations-research tasks with exact, solver-checked verifiers, for RL and evaluation of reasoning and agentic models.**

[![CI](https://github.com/skelf-labs/opsgym/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/skelf-labs/opsgym/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg?style=flat-square)](LICENSE)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776ab.svg?style=flat-square)](pyproject.toml)
[![Gymnasium](https://img.shields.io/badge/gymnasium-OpsGym%2F*--v0-9cf.svg?style=flat-square)](docs/environment.md)
[![Status](https://img.shields.io/badge/status-research-yellow.svg?style=flat-square)](#status)

[Results](#results) ·
[Quickstart](#quickstart) ·
[Families](#task-families) ·
[Interfaces](#interfaces) ·
[Tasks spec](docs/tasks.md) ·
[Environment](docs/environment.md) ·
[Baselines](docs/baselines.md) ·
[Cite](#citation)

</div>

---

## The problem

Reinforcement learning on reasoning and agentic models needs tasks whose answers a
program can check. For many procedurally generated reasoning tasks, that check is a
match against a single correct answer. Operations problems such as scheduling,
routing, packing, rostering and batching allow a finer check. **Any answer can be checked
exactly for feasibility, its objective can be computed exactly, and an exact solver
can certify the optimum.** The reward can therefore say *how close to optimal* a
feasible answer is, without a judge model.

opsgym generates such tasks from a seed:

- **Seven task families**: five classic problems and two *perturb-and-repair* families.
  In the repair families, a feasible plan is broken by a seeded disruption and the
  agent must restore it.
- **Easy, medium and hard** presets, plus every generator knob exposed for curricula.
- **One exact verifier per family.** It checks feasibility, computes the objective,
  and reports the **optimality gap** against an exact reference: OR-Tools CP-SAT,
  or dynamic programming. The reference was proven optimal on every benchmark
  instance.
- **A reward defined exactly**: 0 if infeasible, else `max(0, 1 − gap)`
  ([spec](docs/tasks.md#reward)).
- **Deterministic**: a task is a pure function of (family, difficulty, seed), with
  fixed train/dev/test seed ranges.

## Results

<!-- results:start -->
Mean reward over 30 test seeds per cell (`random / greedy`). The exact optimum
scores 1.00 everywhere: CP-SAT or exact DP **proved optimality on all 630
instances**. Infeasible answers score 0. Produced by
[`benchmarks/benchmark.py`](benchmarks/benchmark.py); raw rows in
[`baselines_v0.csv`](benchmarks/results/baselines_v0.csv); confidence intervals, gaps
and paired comparisons in [`docs/baselines.md`](docs/baselines.md).

| family | easy: random / greedy | medium: random / greedy | hard: random / greedy |
|---|---|---|---|
| `jobshop` | 0.62 / 0.93 | 0.46 / 0.89 | 0.33 / 0.86 |
| `cvrp` | 0.72 / 0.87 | 0.54 / 0.80 | 0.46 / 0.74 |
| `knapsack` | 0.71 / 0.98 | 0.82 / 0.97 | 0.80 / 0.96 |
| `rostering` | 0.63 / 0.88 | 0.34 / 0.78 | 0.27 / 0.61 |
| `order_batching` | 0.82 / 0.87 | 0.78 / 0.87 | 0.71 / 0.89 |
| `jobshop_repair` | 0.65 / 0.99 | 0.49 / 0.91 | 0.23 / 0.79 |
| `roster_repair` | 0.96 / 0.97 | 0.56 / 0.57 | 0.20 / 0.23 |

- **Room above simple heuristics.** The greedy heuristic leaves 0.11–0.26 reward
  (11–26% gaps) on medium and hard `jobshop`, `cvrp` and `order_batching`, 0.21 on
  hard `jobshop_repair`, 0.39 on hard `rostering`, and 0.77 on hard `roster_repair`.
- **Feasibility is the hard part in rostering and repair.** Greedy rostering gets
  stuck on 9 of 30 hard instances. Direct-substitution repair fails on 13 of 30
  medium and 23 of 30 hard `roster_repair` instances. Those difficulties
  deliberately include absences that no single substitute can cover.
- **Some cells are near-saturated by greedy**, and we flag them: `knapsack` (gap
  1.6–3.5%), `jobshop_repair` easy (0.7%) and `roster_repair` easy (optimal whenever
  feasible). Use them as curriculum stages, not as headline evaluations.
- **A small local language model scores below random.** Qwen2.5-1.5B-Instruct
  (4-bit, CPU, answering without reasoning) gives 2 feasible answers out of 210 easy
  tasks and is below the random baseline in every family. This is a floor for 1–2B
  models, not a statement about larger ones
  ([details](docs/baselines.md#language-model-baselines)).
<!-- results:end -->

## Quickstart

```bash
git clone https://github.com/skelf-labs/opsgym.git
cd opsgym
python -m venv .venv && . .venv/bin/activate     # Python 3.10–3.13
pip install -e .                                  # installs gymnasium and ortools
```

Generate a task, score answers against the exact optimum, then run the same kind of
task as a Gymnasium episode ([`examples/python/quickstart.py`](examples/python/quickstart.py);
CI runs this file and checks that it matches the block below):

<!-- quickstart:start -->
```python
import json

import gymnasium as gym

import opsgym  # also registers the OpsGym/* Gymnasium IDs

# 1. Plain API: generate a task, then score answers against the exact optimum.
task = opsgym.generate("jobshop", seed=7, difficulty="easy")
print(task.id)
print(task.prompt.splitlines()[0])

greedy = opsgym.get_family("jobshop").heuristic(task.instance)
score = opsgym.verify(task, "My schedule:\n```json\n" + json.dumps(greedy) + "\n```")
print(f"greedy: feasible={score.feasible} makespan={score.objective} "
      f"optimum={score.reference_objective} gap={score.gap:.3f} reward={score.reward:.3f}")

broken = {"start_times": [[0, 0, 0], [0, 0, 0], [0, 0, 0]]}
score = opsgym.verify(task, broken)
print(f"broken: feasible={score.feasible} reward={score.reward}")
print(f"        {score.violations[0]}")

# 2. Gymnasium: one step per episode; the action is the model's answer text.
env = gym.make("OpsGym/Knapsack-Easy-v0")
obs, info = env.reset(seed=0)
answer = json.dumps(opsgym.get_family("knapsack").heuristic(info["instance"]))
obs, reward, terminated, truncated, info = env.step(answer)
print(f"env: {info['task_id']} reward={reward:.3f} terminated={terminated}")
```
<!-- quickstart:end -->

Output:

<!-- quickstart-output:start -->
```
opsgym/jobshop-v0/easy/7
Job-shop scheduling. There are 3 jobs and 3 machines (numbered from 0). Each job is a sequence of operations; each operation needs one machine for a fixed duration. Operations are listed as (machine, duration):
greedy: feasible=True makespan=29 optimum=26 gap=0.115 reward=0.885
broken: feasible=False reward=0.0
        job 0: operation 1 starts at 0 before operation 0 ends at 4
env: opsgym/knapsack-v0/easy/1826704603 reward=1.000 terminated=True
```
<!-- quickstart-output:end -->

From the command line:

```bash
opsgym families                                          # list the families
opsgym generate cvrp --seed 3 --difficulty hard --prompt # print a prompt
opsgym generate cvrp --seed 3 --difficulty hard --solve > task.json
opsgym verify task.json answer.txt                       # score a model's answer
opsgym export --split test --n 100 --out test.jsonl      # a fixed evaluation set
```

## Task families

| family | problem | objective | answer | exact reference | IDs |
|---|---|---|---|---|---|
| `jobshop` | job-shop scheduling: jobs visit every machine in their own order | min makespan | start times | CP-SAT | `OpsGym/JobShop-*` |
| `cvrp` | capacitated vehicle routing from one depot | min total distance | routes | DP (Held–Karp + set partition) | `OpsGym/CVRP-*` |
| `knapsack` | 0/1 knapsack, one or two capacity dimensions | max value | item indices | DP | `OpsGym/Knapsack-*` |
| `rostering` | shift rostering with coverage, availability, rest and consecutive-day rules | min cost | one shift string per employee | CP-SAT | `OpsGym/Rostering-*` |
| `order_batching` | warehouse order batching with S-shape picker routing | min travel | batches of orders | DP (set partition) | `OpsGym/OrderBatching-*` |
| `jobshop_repair` | a schedule broken by machine slowdowns and maintenance windows | min makespan | start times | CP-SAT | `OpsGym/JobShopRepair-*` |
| `roster_repair` | a roster broken by absences and demand rises; hard cases need swap chains | min cost + 10 per changed entry | shift strings | CP-SAT | `OpsGym/RosterRepair-*` |

Each family has `Easy`, `Medium` and `Hard` IDs, in a single-step and an
`-Interactive` variant: for example `OpsGym/CVRP-Hard-v0` and
`OpsGym/CVRP-Hard-Interactive-v0`, 42 IDs in all. Instance sizes, generator knobs,
rules, objectives and baselines are specified in [`docs/tasks.md`](docs/tasks.md).

## Interfaces

One core (`generate`, `verify`) with thin adapters:

| interface | how | status |
|---|---|---|
| Python API | `opsgym.generate(family, seed, difficulty) -> Task`, `opsgym.verify(task, answer) -> Score` | stable for v0 |
| Gymnasium | `OpsGym/<Family>-<Difficulty>-v0` (one step: prompt → answer → reward) and `...-Interactive-v0` (`check` for verifier feedback, then `submit`); text spaces; `check_env` passes on all 42 IDs in CI | stable for v0 |
| reasoning-gym | `opsgym.integrations.reasoning_gym`: a `ProceduralDataset` with `score_answer`; `register()` adds `opsgym_<family>` to reasoning-gym's registry | experimental; tested against reasoning-gym 0.1.25 |
| verifiers | the `opsgym-verifiers` taskset (`verifiers.v1`, Python 3.11+): `vf-validate opsgym-verifiers --taskset.family cvrp --runtime.type subprocess` | experimental; tested against verifiers 0.5.1 |
| LLM baseline | `python -m opsgym.baselines.llm`: prompts any OpenAI-compatible chat endpoint at temperature 0 with a fixed template, scores replies with `opsgym.verify`, and records every reply ([results](docs/baselines.md#language-model-baselines)) | experimental |
| datasets | `opsgym export` writes JSONL or a Hugging Face `datasets` dataset with fixed columns; splits by seed range (test 0–9,999, dev 10,000–19,999, train 20,000+) | stable for v0 |

The environment contract (spaces, episodes, seeding, `info` keys) is in
[`docs/environment.md`](docs/environment.md). Install extras with
`pip install -e ".[hf,reasoning-gym,verifiers]"`.

## Status

This is a research release (v0, not on PyPI). The main baselines are non-learned
(random, greedy, exact solver). The only language-model result so far is a floor:
one 1.5B open model on the easy tasks. No model has been trained on these tasks yet,
and model results are added only from committed runs. The
instances are deliberately small, so that every reference optimum can be proven
in seconds.

CI runs the tests (including the golden task hashes), the quickstart and the
committed-baseline check on Linux (Python 3.10 and 3.13), macOS (3.13) and Windows (3.13).

opsgym is built by [Skelf Labs](https://github.com/skelf-labs), an open-research AI
lab based in Scotland, as part of its work on environments whose rewards are
computed by the world rather than judged. Its warehouse simulator,
[WareMax](https://github.com/skelf-labs/waremax), is the long-horizon counterpart
to the single-decision tasks here.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Verifier audits are especially welcome. A
bug that lets an infeasible or suboptimal answer earn reward should be reported
privately ([`SECURITY.md`](SECURITY.md)).

## Citation

```bibtex
@software{opsgym,
  author  = {{Skelf Labs}},
  title   = {opsgym: procedural operations tasks with exact, solver-checked verifiers},
  url     = {https://github.com/skelf-labs/opsgym},
  version = {0.1.0},
  year    = {2026}
}
```

See also [`CITATION.cff`](CITATION.cff). Licensed under [Apache-2.0](LICENSE).
