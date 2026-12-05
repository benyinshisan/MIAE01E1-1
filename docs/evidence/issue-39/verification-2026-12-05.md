# Issue #39 / #29 independent command check

Verified 2026-12-05 from main `3d9465e` in a fresh checkout, CPU only, with the
isolated interpreter `~/miae01-readiness/env/bin/python`
(Python 3.12.16, torch 2.4.1+cpu, NumPy 2.5.4, Gymnasium 1.0.0, ALE 0.10.1,
opencv-python-headless 5.0.0.93). No training beyond the documented 5k smoke;
no weights, checkpoints or ROM files were copied or committed.

## Package manifests and ROM

- `pyproject.toml` name/version `miae01-dqn`/`0.1.0`, `requires-python>=3.12`,
  no runtime dependency list; `environment.yml`/`requirements.txt` remain the
  dependency source.
- `requirements-pong-challenger.txt` includes `requirements.txt` plus
  PettingZoo 1.28.0, multi-agent-ale-py 0.1.12, pygame-ce 2.5.7.
- `ale-py==0.10.1` ships 108 `*.bin` ROMs; `pong.bin` SHA-256 is
  `41623e3c26148f96cbe77d56512845d224a63c8fe5bf90e38527155e39ec96d3`,
  matching the value in `docs/reproduction-recipes.md`.

## Commands run

```bash
python -m pytest -q
# 230 passed, 26 deprecation warnings in 90.89s

python -m pytest -q tests/test_runner_cross.py tests/test_checkpoint_resume.py \
  tests/test_summary.py tests/test_training_integration.py tests/test_evaluator.py
# 64 passed in 26.80s

python -m miae01_dqn.runner --smoke --config configs/smoke-evaluation.yaml \
  --seed 1 --device cpu --log-dir /tmp/i39smoke --run-name i39-3game
# complete: 5,000 steps, 20,000 nominal frames, 1,187 updates,
# 3 scores [-21.0, -21.0, -21.0], wall clock 30.4s
# artifacts: config.json, environment.json, result.json, evaluations.json,
# metrics.jsonl, events.out.tfevents.*, curves.png, progress.json

python -m miae01_dqn.summary --runs-dir runs --output-dir /tmp/i39summary --seeds 1,2,3
# mean -6.722222, sample std 13.165457 (ddof=1), normalized 46.59%,
# verdict "not supported: above random but not positive", 1 expected warning

python tools/verify_pong_imitation_evidence.py --root docs/evidence/pong-imitation
# formal_win_rate 0.86, formal_gate true,
# top_k 64/19172/37, uniform 64/19792/25, demo_case formal-70304

python tools/check_training_resume.py
# Runner save options: --checkpoint-every-steps, --save-checkpoints
# Runner resume options: --resume-from
```

Seed-1 archived settings checked from `runs/seed1_cap200k_complete/`:
2,500,000 agent steps, 200,000 replay capacity, evaluation every 1,000,000
nominal frames, 30 games, epsilon 0.05, 18,000-frame cap, final mean 8.466667.
Ten evaluation rounds, each with 30 scores.

## Replay with the frozen non-Git inputs

In a separate CPU run at `3d9465e`, the matching 5M target and three formal
student weights were available. `verify-manifest` checked all 320 starts in
`docs/evidence/pong-imitation/search/scenarios.json`. The formal replay script
matched nine full-game scores, frame counts, termination states, ordinary
points and serve penalties. The commands and required hashes are in the
[reproduction recipes](../../reproduction-recipes.md#五失敗用例回放50pr-50).
The 5k smoke and the replay verify separate parts of the instructions. Current
clean-environment sign-off by a team member remains pending for #29 and #39.

## Artifact/docs correction

`docs/reproduction-recipes.md` section 5 and its closing paragraph still said
PR #50 was unmerged on main. The merge commit `80ea7a0` is an ancestor of
`3d9465e`; both notes were corrected. `docs/cross-tests-runner.md` records the
Issue #13 non-implementer run at 69 passed on 2026-11-21 (base `7a73983`);
that history is unchanged and not re-claimed here.
