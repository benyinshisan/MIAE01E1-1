# DQN Replication — Human-level Control through Deep Reinforcement Learning

Replication of **Mnih et al., "Human-level control through deep reinforcement learning", *Nature* 518:529–533 (2015)**, for the course *MIAE01 — Machine Learning Programming and Tools* (MUST, AY 2026–2027).

We test the paper's central claim on a **reduced scale**: one game, 2.5M agent decisions (10M nominal raw frames). Results are reported with the deviations and counting conventions that limit the comparison; see the [paper/code audit](docs/paper-code-audit.md).

---

## Status

Seed 1 provenance and cross-machine investigation: [signed training retrospective](docs/seed1-training-retrospective.md), including the original launch command, effective configuration, environment sources and checkpoint verification for Issue #38.

Seed 1 cross-platform follow-up: [RTX 5880 training and fixed-input diagnosis](docs/seed1-5880-reproduction.md), with the completed 2.5M-step run, per-game evaluation records and environment fingerprints for Issue #38.

> **All eight modules are integrated into `main`.** See [implementation and verification](docs/full-implementation.md) for numerical details, and [course delivery](docs/course-delivery.md) for the current evidence and review checklist.

| Part | State |
|---|---|
| Environment — conda (`environment.yml`) | ✅ verified from a clean environment (Python 3.12.16, Windows, CPU build) |
| Environment — Colab (`requirements.txt`) | Single-session 2.5M run archived on T4; the two-L4 operator export and notebook are now archived and independently checked for file integrity. Deleted VM-side records and the retained evidence scope are documented in [Issue #40 evidence](docs/evidence/issue-40/README.md). See the [Colab runbook](docs/colab-training.md). |
| Package skeleton (`miae01_dqn/`, `pyproject.toml`) | ✅ done — importable, `pytest` green |
| Architecture & invariants (`docs/architecture.md`) | ✅ done |
| Module implementation (`miae01_dqn/`) | Integrated, with independent training/evaluation acceptance recorded in Issues #13 and #39 |
| Smoke run / main experiment | Two GPU 5k runs and a clean-environment CPU 5k run verified; all three seeds completed 2.5M decisions. See [signed report](docs/implementation-report.md), [evidence](docs/validation.md) and the [three-seed summary](docs/evidence/issue-28/summary.md). |

---

## 1. What we reproduce

**Main replication question:**

> Does a DQN using Atari frames as observations and game rewards for learning exceed the published professional human baseline on Pong under our reduced setting (2.5M decisions and 200k replay capacity)?

**Reference numbers** (paper, Extended Data Table 2, p. 11):

| Metric | Value |
|---|---|
| DQN | **18.9** (±1.3) |
| Professional human | **9.3** |
| Random policy | **−20.7** |
| Human-normalized | 132.0% |

Normalization: `100 × (ours − random) / (human − random)`.

**Verdict:** The archived three-seed mean is −6.722 ± 13.165 (sample standard deviation), below the published professional human baseline of 9.3. The above-human claim is *not supported under our reduced-scale setting*. All three seed means exceed the published random-policy baseline.

**Second claim:** Following Extended Data Figure 2b, we tested whether the trained Pong agent gives the action that wins the next point a higher Q-value in paired comparisons from the same state. Nine of 30 eligible pairs supported the action ranking. The claim is *not supported on the tested 4070 seed 1 checkpoint* under the fixed greedy continuation policy. [Experiment and raw evidence](docs/evidence/issue-44/summary.md)

**Not reproduced:** generality across 49 games (hardware-limited; every deviation from the paper, with the reason, is listed in [`docs/deviations.md`](docs/deviations.md)).

**Training-budget extension:** three matched runs at 200k replay capacity gained **29.856 ± 4.317** raw points from 2.5M to 5M decisions (mean and sample standard deviation of the paired gains). All three 5M seed means exceeded the published human baseline. Their mean was **15.356 ± 4.610**. [Results and learning curves](docs/evidence/issue-41/summary.md) · [Reproduction command](docs/training-budget-comparison.md)

---

## 2. Quick start

Windows PowerShell users can follow the [step-by-step reproduction recipes](docs/reproduction-recipes.md)
for installation, a 5k smoke run, evaluation settings, full-run commands and output inspection.

### Option A — conda

```bash
conda env create -f environment.yml
conda activate miae01-dqn
```

`environment.yml` intentionally does **not** install PyTorch, because the right wheel depends on
the hardware. Install it once, with the build that matches your machine:

```bash
# CPU-only machine (~200 MB)
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu

# CUDA machine (~2.4 GB)
pip install torch==2.4.1
```

Verified combination: Python 3.12.16, `gymnasium==1.0.0`, `ale-py==0.10.1`, `numpy==2.5.4`, `torch==2.4.1+cpu`.

### Install the package

This step makes `import miae01_dqn` and `python -m miae01_dqn.runner` work from any directory:

```bash
python -m pip install -e .
python -m pip install -r requirements-test.txt
python -m pytest -q
```

`requirements-test.txt` installs the core stack and pytest. Core DQN, image
preprocessing, and simulator-independent search tests run with this setup.

#### Arena / challenger tests (optional)

The two-player backend uses PettingZoo, Multi-Agent ALE, and pygame-ce.
Multi-Agent ALE 0.1.12 has no Windows wheel. Install the backend in Linux or WSL:

```bash
python -m pip install -r requirements-pong-challenger.txt
```

Tests that require the real arena skip when a backend dependency is absent.
The 5M seed 1 checkpoint enables three weight-dependent tests. Point
`MIAE01_TARGET_AGENT` to its location outside Git. Its required SHA-256 is
`924f554ab4a130a80496926ac95e5e8750649df1be01ab3e2c701cb962d76bf2`.
Use the [weight importer](tools/import_challenger_weights.py) to validate and
extract the team's weight archive.

For the pinned December 6 Linux verification route, create a Python 3.12 virtual
environment, install CPU `torch==2.4.1`, then install
`requirements-verification.txt` and this package. This route pins NumPy 2.5.5;
the historical Conda route retains 2.5.4. Each run records its actual versions.

### Editing the code after installation

`pip install -e .` is an *editable* install: the entry in `site-packages` is a link to this
source tree, so changes to `.py` files take effect on the next run — **no reinstall needed**.
Reinstall only when `pyproject.toml` changes (metadata, package layout).

To confirm you are running the editable copy rather than a stale installed one:

```bash
python -c "import miae01_dqn; print(miae01_dqn.__file__)"
# the path must be inside this repository, not under site-packages/
```

### Colab

The [Colab runbook](docs/colab-training.md) records the completed single-session
T4 run at `d3b95ba`, the two-L4 Drive resume export, and the remaining measurement scope.

```python
!git clone https://github.com/benyinshisan/MIAE01E1-1.git
%cd MIAE01E1-1
!pip install -q -r requirements.txt
!pip install -q -e .
!python -m miae01_dqn.runner --smoke --device cuda --run-name colab-smoke
```

`requirements.txt` omits PyTorch because Colab already ships a CUDA build.
The [Colab training runbook](docs/colab-training.md) gives the GPU smoke test,
200k replay cost probe and long-run artifact checklist.

---

## 3. Expected outputs and runtimes

Each run writes to `runs/<env_id>__seed<seed>__cap<capacity>__<timestamp>/` by default:

| Artifact | Content |
|---|---|
| `events.out.tfevents.*` | TensorBoard scalars: `episodic_return`, `epsilon`, `td_loss`, `q_values`, `SPS` |
| `config.json` | full resolved configuration for that run (`config.initial.json` preserves a pre-resume total when extended) |
| `result.json` | final evaluation: per-episode scores, mean, std, normalized score; written only for a complete run |
| `checkpoint.pt` | optional full training state from `--checkpoint-every-steps`; local only, copy with `metrics.jsonl` |
| `resume.json` | optional resume history; `failure.previous.json` keeps an earlier failure record |

Measured full 2.5M runs took **3.25 h on the RTX 3080 Laptop** and **78.25 min on
the RTX 5880 Ada** in their archived environments. These are observed runtimes,
including periodic evaluation, rather than a hardware-only comparison. The
December 6 clean CPU 5k smoke took **35.5 s end to end** on the 5880 host.

Memory: the replay buffer stores one `uint8` array of shape `(capacity, 4, 84, 84)`, i.e. **≈5.6 GB at 200k**. One million full stacks need ≈28 GB before other runtime allocations. Our archived experiments use 200k; a machine with sufficient RAM can support a larger capacity as a separately specified experiment.

### Checkpoint and exact resume

`--save-checkpoints` keeps its historical behavior: it writes only the final
weights/optimizer/RNG `agent.pt`. Full training state is explicit:

```bash
python -m miae01_dqn.runner --seed 1 --device cpu --replay-capacity 200000 \
  --total-agent-steps 2500000 --checkpoint-every-steps 50000 --save-checkpoints
python -m miae01_dqn.runner --resume-from runs/<run-directory>
```

`--checkpoint-every-steps` writes an atomic, validated `checkpoint.pt` containing
the agent, replay ring and sampling RNG, trainer counters (including the bounded
recent-100 returns), current observation, complete ALE/wrapper state with its
RNG, evaluator seed stream, global RNGs and the exact `metrics.jsonl` prefix.
`--resume` is an alias for `--resume-from`. Resume requires the same runtime
versions and device, and the checkpoint must travel with the same run's
`metrics.jsonl`. See [docs/checkpoint-resume.md](docs/checkpoint-resume.md) for
the format, exactness conditions, interruption rules and local verification.

### Aggregate completed runs

After the per-seed runs exist, one command builds the traceable comparison from the raw logs:

```bash
python -m miae01_dqn.summary --runs-dir runs --output-dir docs/evidence/issue-28 --seeds 1,2,3
```

It writes `summary.md`, `summary.json`, per-seed and learning-curve CSVs, and
`learning_curve.png`. Each seed contributes its final 30-game mean; the main
row uses the mean of seed means and the sample standard deviation (`ddof=1`).
Missing seeds, unfinished runs, non-30-game evaluations and configuration
mismatches are listed explicitly instead of being silently dropped.

---

## 4. Repository layout

```text
.
├── miae01_dqn/              # the package (8 interface modules + summary)
│   ├── __init__.py          # public exports + __version__
│   ├── config.py            # EnvSpec / OptimSpec / AlgoSpec / EvalSpec / RunSpec / RunConfig
│   ├── envs.py              # EnvFactory, EnvHandle
│   ├── buffer.py            # ReplayBuffer, TransitionBatch (numpy only)
│   ├── network.py           # QNetwork (paper CNN)
│   ├── agent.py             # Agent (act / update / sync_target)
│   ├── trainer.py           # Trainer, TrainResult (step-driven loop)
│   ├── evaluator.py         # Evaluator, EvalResult (30-episode protocol)
│   ├── runner.py            # Logger, build_config, run_experiment, CLI entry
│   └── summary.py           # Issue #28: traceable tables, curves and warnings
├── tests/                   # cross-validation tests (written by a non-implementer)
├── docs/
│   ├── architecture.md      # module boundaries, invariants, paper-default table
│   └── deviations.md        # every deviation from the paper, with reasons
├── pyproject.toml           # editable install + pytest config
├── environment.yml          # conda environment (single source of truth)
├── requirements.txt         # pip-only mirror (any Python 3.12 environment)
├── THIRD_PARTY_NOTICES.md   # upstream licences
├── .gitignore
└── .gitattributes
```

Module dependency direction (enforced):

```text
runner → trainer → agent → network
  │         │         └──→ buffer
  │         └──→ envs ──→ config
  └──→ evaluator ─→ agent, envs
```

---

## 5. Reproducibility notes

- `environment.yml` pins NumPy 2.5.4. `requirements.txt` allows NumPy 2.x and
  pins the other listed packages. Install the PyTorch build for your hardware
  and record the installed versions with each experiment.
- **No hard-coded paths**: all paths are derived from `RunConfig.log_dir` and relative paths; the
  repository is checked for absolute paths in the cross-validation tests.
- **Seeds are fixed** per run and recorded in `config.json`.
- **Device is configurable** (`--device cpu|cuda`); results on CPU and GPU are not expected to be
  bit-identical (cuDNN non-determinism).
- Atari ROMs are bundled inside the `ale-py` wheel, so no ROM download step is required.

---

## 6. Starting code, credits and license

The original Torch7 implementation is publicly available at [google-deepmind/dqn](https://github.com/google-deepmind/dqn). This corrects the earlier claim based on the old Code availability redirect. We use the paper and its update equations as references; implementation and numerical choices are documented in [full-implementation.md](docs/full-implementation.md).

| Component | Source | Commit / version | License |
|---|---|---|---|
| Reference implementation | [`vwxyzjn/cleanrl`](https://github.com/vwxyzjn/cleanrl) | `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb` | MIT |
| Atari wrappers, replay buffer | `stable-baselines3` (cleanrl's own `atari_wrappers.py` and `buffers.py` are adapted from SB3) | see `THIRD_PARTY_NOTICES.md` | MIT |
| Algorithm specification | Mnih et al., *Nature* 518:529–533 (2015) | DOI `10.1038/nature14236` | — |

Full license texts and per-file provenance: **`THIRD_PARTY_NOTICES.md`**.

**Implementation and source references**

| Our file | Derived from | What we changed |
|---|---|---|
| `miae01_dqn/envs.py` | cleanrl `atari_wrappers.py` (adapted from SB3) | wrapped into an `EnvFactory`; evaluation env disables life-loss termination; `frameskip=1` |
| `miae01_dqn/buffer.py` | cleanrl `buffers.py` (adapted from SB3) | reduced to a single `uint8` ring array; removed `n_envs` and timeout branches |
| `miae01_dqn/agent.py` | paper, Methods | written for this replication: RMSProp, TD-error clipping, target sync counted in updates |
| `miae01_dqn/trainer.py` | paper, Algorithm 1 | written for this replication: step-driven loop, truncation handling |
| `miae01_dqn/network.py` | Nature DQN architecture and SB3 `NatureCNN` | implements the paper's convolutional Q-network, with SB3 `NatureCNN` as an architectural reference |
| `miae01_dqn/{config,evaluator,runner}.py` | paper | written for this replication |


## December 6 course delivery

Prepared by **陈博文 2260031814**. The [English report](docs/deliverables/MIAE01-DQN-report.pdf),
[editable presentation](docs/deliverables/MIAE01-DQN-presentation.pptx),
[speaker plan and questions](docs/presentation-notes.md), and
[source Markdown](docs/course-report.md) are ready for team review. Group number is
omitted as requested. Classroom presentation, independent document review and
Moodle submission are tracked in #47/#48. `v1.0` still requires all three members'
explicit approval of the same candidate commit.

The new challenger study completes 4,500 learned-policy games and 600 reference
games. Indago-assisted win rates are 90.7%, 88.7% and 97.7% on the three frozen
targets; its advantage over equal-cost ordinary learning is inconclusive.
The unchanged student already wins 88% against each target. See the
[audited matrix](docs/evidence/issue-57/formal/results.md),
[causal evidence](docs/evidence/issue-56/README.md), and
[reproduction entry points](docs/pong-behaviour-reproduction.md).

Final verification: Linux **236 passed** with the challenger dependencies,
Mondayindago, and supplied weights. The Windows core environment ran
**224 passed, 12 skipped**. With Mondayindago on `PYTHONPATH`, Windows ran
**226 passed, 10 skipped**. The fresh CPU 5k smoke completed in 35.50 s
including evaluation. [Verification record](docs/evidence/course-delivery-20261206/README.md).

The original single-player ε=0 opening study found **0/100 development failures**
and **0/64 failures in both selected holdout sets**. Its dual-class and cross-seed
failure acceptance conditions remain open: [complete negative result](docs/evidence/issue-25/README.md).
