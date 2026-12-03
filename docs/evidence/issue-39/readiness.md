# Pong training and evaluation readiness

Verified on 2026-11-30, starting from `d1af1f5` and applying the frame-contract
fix in `7481696`. [Readiness data](readiness.json) includes the resolved run
configurations, environment metadata, full evaluation vectors and training
metrics used for the comparisons.

## Fresh Conda environment

The README's Conda, CPU Torch, editable install and test requirements commands
completed on WSL. The fresh environment used Python 3.12.16, Torch 2.4.1+cpu,
NumPy 2.5.4, Gymnasium 1.0.0 and ALE 0.10.1. The full suite at this stage passed
106 tests. A real Pong 5k CPU smoke run completed 5,000 decisions and 1,187
gradient updates in 27.4 seconds including evaluation and artifact generation.
It wrote the documented JSON, TensorBoard, metrics and plot files. The smoke
profile uses two evaluation games.

```bash
conda env create -f environment.yml
conda activate miae01-dqn
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m pip install -r requirements-test.txt
python -m pytest -q
python -m miae01_dqn.runner --smoke --seed 1 --device cpu --run-name clean-conda-seed1
python -m miae01_dqn.summary --runs-dir runs --output-dir /path/to/summary --seeds 1,2,3
```

The regenerated historical table gave −6.7222 ± 13.1655 and included the
expected warning about missing capacity-ablation runs. The 2.5M-decision
main training job was not repeated in this CPU environment.

## RTX 4070 Ti SUPER comparison

Three real Pong runs on the same GPU and software stack used seed 1, 200k
capacity and 16,000 decisions, including 875 updates each. Two used a scheduled
evaluation at 52,000 nominal frames and the runner's final evaluation at 64,000.
The third evaluated only at the end. Each evaluation recorded 30 raw game scores
at ε=0.05 with an 18,000-frame per-game cap.

```bash
printf 'eval:\n  every_frames: 52000\n' > early-eval.yaml
printf 'eval:\n  every_frames: 1000000\n' > final-eval.yaml
python -m miae01_dqn.runner --config early-eval.yaml --device cuda --seed 1 \
  --replay-capacity 200000 --total-agent-steps 16000 --run-name same1 --save-checkpoints
python -m miae01_dqn.runner --config early-eval.yaml --device cuda --seed 1 \
  --replay-capacity 200000 --total-agent-steps 16000 --run-name same2 --save-checkpoints
python -m miae01_dqn.runner --config final-eval.yaml --device cuda --seed 1 \
  --replay-capacity 200000 --total-agent-steps 16000 --run-name final_only --save-checkpoints
```

The three runs had equal training metrics after removing elapsed-time-derived
SPS and evaluation-only metrics. The two equal-cadence runs had identical
evaluation vectors. All three final agent checkpoints had SHA-256
`a4996f55f3d4cf9f7bc56f4f44163e2ad13025a9bfc185532d1887be1db85acb`.
This verifies that the interleaved evaluation did not change the tested training
trajectory. The runs cover 16,000 decisions on one software and hardware stack.

The evaluator frame contract now requires a full action repeat on continuing
decisions and permits a shorter repeat when the game terminates or truncates.
The runner checks the same configuration contract for programmatic and CLI
calls. Existing tests also cover replay successor handling after truncation,
target synchronization by completed updates, and train/eval environment isolation.
