# DQN Replication — Human-level Control through Deep Reinforcement Learning

Replication of **Mnih et al., "Human-level control through deep reinforcement learning", *Nature* 518:529–533 (2015)** for *MIAE01 — Machine Learning Programming and Tools* (MUST, AY 2026–2027).

**Course report:** [English PDF, 9 pages](docs/deliverables/MIAE01-DQN-report.pdf) · [LaTeX source](docs/report-latex/main.tex) · [Overleaf source package](docs/deliverables/MIAE01-DQN-LaTeX-source.zip).

---

## 1. Project Purpose & Main Results

We test whether a Nature DQN agent trained from Atari Pong pixels exceeds the published professional human baseline under our **reduced-scale setting** (single game, 2.5M agent decisions / 10M nominal raw frames, 200k replay buffer).

| Benchmark / Setting | Pong Raw Score (30-game eval) | Verdict / Notes |
| --- | --- | --- |
| Paper — DQN (Extended Data Table 2) | **18.9 ± 1.3** | 50M frames (12.5M decisions), 1M replay buffer |
| Paper — Professional human | **9.3** | Reference threshold (100% normalized) |
| Paper — Random policy | **−20.7** | Baseline (0% normalized) |
| **Ours — 2.5M decisions (3 seeds)** | **−6.722 ± 13.165** | Above-human claim **not supported** at 2.5M; exceeds random ([summary](docs/evidence/issue-28/summary.md)) |
| **Ours — 5M budget extension (3 seeds)** | **15.356 ± 4.610** | Paired gain **+29.856 ± 4.317** from 2.5M→5M; all 3 seeds > 9.3 ([summary](docs/evidence/issue-41/summary.md)) |

- **Second claim (Q-value action ranking, Extended Data Fig. 2b):** 9/30 eligible pairs supported the ranking on the tested 4070 seed-1 checkpoint (**not supported**; [evidence](docs/evidence/issue-44/summary.md)).
- **Deviations & audits:** Full list of deviations from the paper in [`docs/deviations.md`](docs/deviations.md); paper/code audit in [`docs/paper-code-audit.md`](docs/paper-code-audit.md); dual-player challenger study in [`docs/pong-behaviour-reproduction.md`](docs/pong-behaviour-reproduction.md).

---

## 2. Environment Setup

### Option A — Conda (Pinned Local Environment, Python 3.12)

```bash
conda env create -f environment.yml
conda activate miae01-dqn
```

Install the PyTorch build matching your hardware (omitted from `environment.yml` intentionally):

```bash
# CPU-only (~200 MB)
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu

# CUDA GPU (~2.4 GB; cu121 index ensures CUDA build on both Windows and Linux)
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
```

Install the package in editable mode and run tests:

```bash
python -m pip install -e .
python -m pip install -r requirements-test.txt
python -m pytest -q
```

> For the December 6 pinned Linux verification route (`numpy==2.5.5`, `torch==2.4.1`), install PyTorch first and then run `pip install -r requirements-verification.txt && pip install -e .`. Windows PowerShell walkthrough: [`docs/reproduction-recipes.md`](docs/reproduction-recipes.md).

### Option B — Google Colab (Isolated Environment, Pinned Versions)

Create an isolated `virtualenv` so Colab's preinstalled packages cannot conflict with the pinned stack (in a Colab SSH terminal, omit the leading `!` and `%` prefixes):

```python
!git clone --branch v1.0 --depth 1 https://github.com/benyinshisan/MIAE01E1-1.git
%cd MIAE01E1-1

!pip install -q virtualenv
!virtualenv /content/miae01-env

# Install pinned PyTorch first (use .../whl/cpu on a CPU-only runtime)
!/content/miae01-env/bin/pip install -q torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
!/content/miae01-env/bin/pip install -q -r requirements-verification.txt
!/content/miae01-env/bin/pip install -q -e .

# Verify and run a 5k smoke test (use --device cpu on a CPU-only runtime)
!/content/miae01-env/bin/python -m pytest -q
!/content/miae01-env/bin/python -m miae01_dqn.runner --smoke --device cuda --log-dir my_runs --run-name colab-smoke
```

Use `/content/miae01-env/bin/python` for subsequent training or summary commands in Colab. See [`docs/colab-training.md`](docs/colab-training.md) for T4/L4 notes and Drive resume instructions.

### Platform Boundary & External Files

- **Atari ROMs:** Bundled inside `ale-py==0.10.1` — no external ROM download is needed.
- **Windows vs. Linux/WSL:** Core single-player DQN and simulated search run on Windows and Linux. Real dual-player tests require **Linux/WSL** (`multi-agent-ale-py==0.1.12` has no Windows wheel; those tests are skipped automatically on Windows).
- **Model weights & snapshots:** Excluded from Git by `.gitignore`. Core training runs from scratch with no pretrained weights. Any trained `agent.pt` (produced by `miae01_dqn.runner --save-checkpoints`) can be used directly as the target for the challenger/imitation tools or by setting `MIAE01_TARGET_AGENT` for the 3 weight-dependent arena tests (no fixed SHA-256 is required; optional `--target-sha` / [`tools/import_challenger_weights.py`](tools/import_challenger_weights.py) remain available if you want strict hash verification).

---

## 3. Run Commands

### Quick Smoke Run (5,000 steps)

```bash
python -m miae01_dqn.runner --smoke --device cpu --log-dir my_runs --run-name smoke-check
```

### Main 3-Seed Experiment (2.5M decisions, 200k replay buffer)

Run seed 1 (works directly on Windows PowerShell, Linux, macOS, and Colab; replace `--device cuda` with `--device cpu` if no GPU is available):

```bash
python -m miae01_dqn.runner --seed 1 --device cuda --replay-capacity 200000 --total-agent-steps 2500000 --checkpoint-every-steps 50000 --save-checkpoints --log-dir my_runs
```

Repeat the same command with `--seed 2` and `--seed 3` to complete all three seeds without overwriting the archived `runs/` directory.

Resume an interrupted run from its checkpoint directory (see [`docs/checkpoint-resume.md`](docs/checkpoint-resume.md)):

```bash
python -m miae01_dqn.runner --resume-from my_runs/<run-directory>
```

### Aggregate & Verify Logs

Recompute the 3-seed summary table and learning curves from the archived logs in `runs/` (or pass `--runs-dir my_runs --output-dir my_summary` for newly trained runs):

```bash
python -m miae01_dqn.summary --runs-dir runs --output-dir docs/evidence/issue-28 --seeds 1,2,3
python -m pytest -q
```

---

## 4. Expected Outputs & Runtimes

Each run writes to `<log-dir>/<env_id>__seed<seed>__cap<capacity>__<timestamp>/`:

| Artifact | Description |
| --- | --- |
| `config.json` / `environment.json` | Full resolved config, random seed, and package/hardware versions |
| `metrics.jsonl` & `events.out.tfevents.*` | Step-level scalars (`episodic_return`, `epsilon`, `td_loss`, `q_values`, `SPS`) |
| `result.json` | Final 30-episode evaluation scores, mean, std, and human-normalized score |
| `curves.png` | Per-run training/evaluation curve |
| `checkpoint.pt` / `agent.pt` | Optional resumable state / final weights (ignored by Git) |

- **Observed runtimes:** 5k CPU smoke took **35.5 s** end-to-end; a full 2.5M run (including periodic evaluations) took **78.25 min** on RTX 5880 Ada and **3.25 h** on RTX 3080 Laptop.
- **Memory:** ~**5.6 GB** RAM for the `uint8` replay buffer at 200k capacity (`(200000, 4, 84, 84)`).
- **Latest test suite record:** Linux **236 passed** (with supplied weight); Windows **226 passed, 10 platform skips** ([verification record](docs/evidence/course-delivery-20261206/README.md)).

---

## 5. Repository Layout & Reproducibility Notes

```text
.
├── miae01_dqn/              # Core package: config, envs, buffer, network, agent, trainer, evaluator, runner, summary
├── tests/                   # Cross-validation and integration tests
├── tools/                   # Challenger evaluation, weight import/SHA-256 verification, helper scripts
├── configs/                 # Experiment YAML configs
├── runs/                    # Archived lightweight run logs (no weights/checkpoints)
├── docs/                    # Architecture, deviations, reproduction recipes, evidence, course delivery
├── environment.yml          # Pinned Conda environment
├── requirements*.txt        # Colab, test, dual-player, and Linux verification dependency files
├── pyproject.toml           # Editable package and pytest configuration
└── THIRD_PARTY_NOTICES.md   # Upstream attributions and full MIT license texts
```

- **Dependencies:** Both local Conda (`environment.yml`) and Colab (`requirements-verification.txt` in an isolated `virtualenv`) pin exact package versions; actual runtime versions are logged to `environment.json` per run.
- **Seeds & paths:** Random seeds are fixed per run (`--seed`, saved in `config.json`). No hard-coded local paths exist in tracked source/config files (enforced by `tests/test_runner_cross.py`).

---

## 6. Starting Code, Credits & License

- **Paper:** Mnih et al., *Nature* 518:529–533 (2015), DOI `10.1038/nature14236` (original Torch7 repo: [google-deepmind/dqn](https://github.com/google-deepmind/dqn)).
- **Starting code:** [`vwxyzjn/cleanrl`](https://github.com/vwxyzjn/cleanrl) at commit **`fe8d8a03c41a7ef5b523e2e354bd01c363e786bb`** (**MIT License**), whose Atari wrappers and replay buffer are adapted from [`DLR-RM/stable-baselines3`](https://github.com/DLR-RM/stable-baselines3) (**MIT License**). Full license texts are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

| File | Derived From | Summary of Changes |
| --- | --- | --- |
| `miae01_dqn/envs.py` | CleanRL `atari_wrappers.py` (SB3) | Wrapped into `EnvFactory`; disabled life-loss termination in eval env; `frameskip=1` |
| `miae01_dqn/buffer.py` | CleanRL `buffers.py` (SB3) | Simplified to single `uint8` ring array; removed `n_envs` and timeout branches |
| `miae01_dqn/network.py` | Nature DQN & SB3 `NatureCNN` | Implemented paper CNN architecture with explicit initialization |
| `miae01_dqn/agent.py` | Paper (Methods) | Written for replication: RMSProp, TD-error clipping, update-counted target sync |
| `miae01_dqn/trainer.py` | Paper (Algorithm 1) | Written for replication: step-driven training loop and truncation handling |
| `miae01_dqn/{config,evaluator,runner,summary}.py` | Original for this project | Config schemas, 30-episode evaluator, CLI/checkpointing, traceable aggregation |

---

## 7. Team Contributions & AI Usage Disclosure

| Member | Student ID | Primary Contributions |
| --- | --- | --- |
| 陈博文 | 2260031814 | `network.py`, `agent.py`/`runner.py` integration, independent evaluation, RTX 3080/5880 runs & diagnosis, challenger study, course delivery docs |
| 沈坤龙 | 2260031685 | `envs.py`, trainer integration fixes, full checkpoint/resume, 5M budget extension & capacity ablation, archived challenger experiments |
| 黄俊皓 | 2260032112 | `buffer.py`, `trainer.py`, cross-module verification tests, independent Windows acceptance |

**AI Usage Statement:** AI coding and writing assistants were used to assist with implementation drafting, test construction, data analysis scripts, and documentation editing. All reported experimental metrics are directly generated by executed runs and archived in `runs/` and `docs/evidence/`, and all code, claims, and deliverables are reviewed by the team.

> Release workflow & team sign-off status: see [`docs/course-delivery.md`](docs/course-delivery.md) (Issue #30 tracks explicit approval from all three members before tagging `v1.0`).
