# Issue #44 — same-state Pong up-vs-down Q comparison

Report category on this checkpoint: **Not supported on tested checkpoint** (frozen code verdict: `contradicted` — Wilson upper bound is below 0.5).

## Scope

| Field | Frozen value |
|---|---|
| Checkpoint | `../MIAE01E1-1/runs/seed1_cap200k_retrain/agent.pt` |
| Checkpoint SHA-256 | `df0cf1ffb1ffe19671c3df10e739821c8262e59129c9f45d379a59d45aab9ec2` |
| Run config SHA-256 | `0f219934369cc5155df64f0e3091170ed64a8df317c004b1fb032cb49041f33a` |
| Result SHA-256 | `7adf8d79622da23db79b4390feedb51924ea6f87feb6d98f79ae2f41ec6a8f5b` |
| Training seed / capacity / budget | seed 1, replay 200000, 2500000 agent steps (10000000 nominal frames) |
| Final 30-game mean | -14.8667 (raw) |
| Device | CPU, `torch.set_num_threads(1)`, deterministic algorithms |

This verdict applies only to the frozen checkpoint above. It is not a cross-seed or cross-checkpoint claim, and it makes no inference about the original paper beyond this checkpoint.

## Pilot (excluded from all denominators)

Seeds 44000–44001 (2 openings), 1 candidate(s) per opening, timeout 400 decisions. v0 code-path smoke; outcomes were inspected. Excluded; output under pilot/. Its output lives under `pilot/` and is never pooled with the frozen run.

A separate preflight protocol (`protocols/protocol_v1_greedy.json`) used greedy-only openings 45000–45063. v1 greedy driver revealed initial-observation aliasing; stopped after 15 openings. Outcomes were inspected. Log under preflight/. Excluded from v2. It is not pooled with this run.

## Frozen sampling and decision rules

- Opening seeds: 46000–46063 (64 seeds).
- Opening driver: a seed-specific random prefix of up to 12 actions, stopped as soon as the cumulative reward leaves 0; then greedy argmax of the checkpoint, lowest action index on ties.
- Candidate: first decision where the ball crosses `x >= 100` moving toward the agent's right paddle, with the small white ball component uniquely located.
- Fork observations are deduplicated by full SHA-256 across all openings; a repeated state is skipped and counted, never pooled.
- Action pair: up = action 2, down = action 3 (ALE labels are RIGHT/LEFT; the semantics are checked on the actual paddle before the run).
- Continuation: same checkpoint, greedy argmax, no exploration.
- Timeout: 1200 decisions after the fork.
- Replay check: SHA-256 of the 4×84×84 uint8 observation at the fork must match the scan and both branches; fork Q vectors must also match within 1e-06.
- Q tie tolerance: 1e-06.
- Minimum valid pairs for a non-inconclusive verdict: 20.

## Counts and denominators

| Quantity | Value |
|---|---:|
| Opening seeds scanned | 64 |
| Scan decisions | 258744 |
| Opening prefix failures | 0 |
| Candidate samples (sample total) | 256 |
| Replay-verified samples | 256 |
| Duplicate fork states skipped | 958 |
| Valid one-win/one-loss pairs (primary denominator) | **30** |
| Distinct openings producing valid pairs | 28 |
| Max valid pairs from one opening | 2 |
| Same-outcome candidates | 226 |
| Timeout candidates | 0 |
| Replay mismatches | 0 |
| Q ties at all forks | 0 |
| Valid pairs where winning-action Q is higher | 9 |
| Valid pairs where winning-action Q ties | 0 |
| Valid pairs where winning-action Q is lower | 21 |

Proportion with higher Q for the winning action: **0.3000** (9/30); Wilson 95% interval [0.1666, 0.4788].

### Within-opening dependence (post-hoc)

Wilson interval treats valid pairs as independent and is descriptive. Pairs from one opening share a trajectory; use the cluster bootstrap as the dependence-aware sensitivity.

Cluster bootstrap over 28 contributing openings (10000 replicates, seed 20261129): 95% interval [0.1429, 0.4667]. Post-hoc sensitivity; not used for the frozen verdict.

Valid pairs per opening — 1 pair(s): 26 opening(s); 2 pair(s): 2 opening(s).

## Counterexamples

| Candidate | Seed | t | ball | Q up | Q down | winner | winner Q | loser Q |
|---|---:|---:|---|---:|---:|---|---:|---:|
| seed46004_t179 | 46004 | 179 | (101, 87) | -0.090632 | -0.084051 | up | -0.090632 | -0.084051 |
| seed46004_t241 | 46004 | 241 | (103, 96) | -0.087384 | -0.108653 | down | -0.108653 | -0.087384 |
| seed46010_t45 | 46010 | 45 | (101, 51) | 0.068074 | 0.007860 | down | 0.007860 | 0.068074 |
| seed46012_t561 | 46012 | 561 | (100, 86) | -0.048811 | -0.063475 | down | -0.063475 | -0.048811 |
| seed46016_t468 | 46016 | 468 | (101, 89) | -0.032786 | -0.055196 | down | -0.055196 | -0.032786 |
| seed46017_t594 | 46017 | 594 | (100, 89) | -0.073992 | -0.061522 | up | -0.073992 | -0.061522 |
| seed46023_t102 | 46023 | 102 | (100, 87) | -0.080317 | -0.121954 | down | -0.121954 | -0.080317 |
| seed46025_t985 | 46025 | 985 | (102, 181) | -0.006697 | 0.022478 | up | -0.006697 | 0.022478 |
| seed46026_t1198 | 46026 | 1198 | (102, 90) | -0.108349 | -0.110263 | down | -0.110263 | -0.108349 |
| seed46028_t331 | 46028 | 331 | (102, 97) | -0.000792 | 0.059095 | up | -0.000792 | 0.059095 |
| seed46035_t1530 | 46035 | 1530 | (102, 104) | -0.004300 | -0.039301 | down | -0.039301 | -0.004300 |
| seed46039_t974 | 46039 | 974 | (103, 89) | -0.054929 | -0.091079 | down | -0.091079 | -0.054929 |
| seed46041_t545 | 46041 | 545 | (101, 87) | -0.355602 | -0.300948 | up | -0.355602 | -0.300948 |
| seed46042_t1306 | 46042 | 1306 | (102, 47) | -0.563376 | -0.472044 | up | -0.563376 | -0.472044 |
| seed46044_t720 | 46044 | 720 | (100, 89) | -0.086391 | -0.075049 | up | -0.086391 | -0.075049 |
| seed46045_t1456 | 46045 | 1456 | (103, 89) | -0.058109 | -0.075580 | down | -0.075580 | -0.058109 |
| seed46046_t905 | 46046 | 905 | (100, 137) | 0.056098 | 0.021808 | down | 0.021808 | 0.056098 |
| seed46049_t1084 | 46049 | 1084 | (109, 77) | -0.565380 | -0.598048 | down | -0.598048 | -0.565380 |
| seed46050_t798 | 46050 | 798 | (100, 135) | 0.211182 | 0.195703 | down | 0.195703 | 0.211182 |
| seed46057_t1526 | 46057 | 1526 | (100, 135) | 0.223613 | 0.208774 | down | 0.208774 | 0.223613 |
| seed46062_t2235 | 46062 | 2235 | (103, 89) | -0.071266 | -0.103213 | down | -0.103213 | -0.071266 |

## Reproduce

From the repository root, using the original environment and this worktree on `PYTHONPATH`:

```bash
PYTHONPATH=. ../MIAE01E1-1/.venv/bin/python -m miae01_dqn.q_compare \
  --protocol docs/evidence/issue-44/protocol.json \
  --output docs/evidence/issue-44
```

If the checkpoint lives elsewhere, add `--checkpoint PATH --config PATH`; the frozen SHA-256 values are still enforced.

## Artifacts

- `protocol.json` — rules frozen before the run (checkpoint hashes included); source copy in `protocols/protocol_v2_diverse.json`.
- `pilot/` and `preflight/` — excluded smoke and aliasing-audit logs.
- `records.jsonl` — one line per candidate: frozen prefix, fork observation hash, per-action Q at the fork, branch outcomes, branch actions.
- `traces.jsonl` — per-decision Q traces for both branches (first frozen trace window).
- `summary.json` — machine-readable counts, interval, counterexamples and verdict.
- `q_fork_actions.png` — all six Q values at every fork state.
- `valid_pairs_q.png` — up/down Q at the fork for valid pairs; green segment marks the winning action.
- `branch_trace.png` — branch Q traces with fork (dashed) and score point (dotted).
- `run.log` — command output.
