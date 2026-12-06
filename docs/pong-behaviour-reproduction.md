# Challenger study: reproduction entry points

Prepared by **陈博文 2260031814**, 2026-12-06. Linked tasks: DQN #56/#57,
Mondayindago #17. The study uses Linux/WSL for Multi-Agent ALE.

## Environment and immutable inputs

The executed environment is Python 3.12.2, PyTorch 2.4.1+cpu, NumPy 2.5.5,
Gymnasium 1.0.0, ALE-Py 0.10.1, PettingZoo 1.28.0, Multi-Agent ALE 0.1.12 and
pygame-ce 2.5.7. Full installed versions are in
`evidence/issue-57/pilot/evidence/environment-freeze.txt`.
Install CPU PyTorch first, then `requirements-verification.txt` and this package.
Place the checked-out Mondayindago `src` directory and this repository on
`PYTHONPATH`; the required module is `indago_lite.pong_behaviour`. No Parking or
BiGym runtime is needed for this module. Each worker uses one torch/BLAS thread.

The exact Monday module is published at commit
[`264b34936b5dc59e956980619a7a2eb24fe8d863`](https://github.com/can-can-need-json/Mondayindago/tree/264b34936b5dc59e956980619a7a2eb24fe8d863)
in the author's fork and submitted upstream as
[Mondayindago PR #18](https://github.com/benyinshisan/Mondayindago/pull/18).
Use that revision while the PR is under review; the upstream main branch does
not yet contain `indago_lite.pong_behaviour`. The DQN companion is
[PR #60](https://github.com/benyinshisan/MIAE01E1-1/pull/60).

Obtain the team's four-file weight archive from its custodian. The importer
validates the three 5M target hashes and student 29102 against prior Git records
before writing any file, and rejects a destination inside Git. In these examples
`$Archive`, `$Weights` and `$Output` are user-selected paths; output directories
must be fresh and remain outside Git.

```powershell
python -m tools.import_challenger_weights $Archive --out $Weights --audit $HandoffAudit
```

The baseline project commit is `ef5875a2be3d971a5f5288c4eb586ba094061dce`.
New experiment source is identified byte-for-byte by each protocol's
`source_sha256` and the formal `source-dependencies.json`, including the Monday
module hash. Exact file hashes, rather than a later presentation commit, identify
the source that produced the experiments.

## Checks and experiments

First verify the four weights and archived complete games:

```powershell
python -m tools.check_challenger_handoff --weights $Weights --out $HandoffResult --device cpu
```

The fixed-weight CUDA diagnostic requires `--disable-tf32` for agreement with
all four archived games in the measured CUDA environment. Formal research uses CPU.

The archived pilot manifests supply exclusion families for a formal reproduction:

```powershell
python -m tools.run_pong_behaviour_formal --weights $Weights --pilot docs/evidence/issue-57/pilot/behaviour-pilot-v1 --out $Output --workers 24
```

The command freezes 9 search jobs, 27 training processes and 45 checkpoint
evaluations before reporting complete results. It does not resume a partially
populated output directory. The full run completed on a 64-core host; per-job
elapsed times are retained in `search.json`, `training.json` and evaluation JSON.
Model archives remain small because the option selectors have 7→64→64→32 layers.
The 45 final model hashes were independently verified after retrieval.

Evaluate unchanged reference policies on the same openings:

```powershell
python -m tools.evaluate_pong_reference_policies --weights $Weights --openings $SealedOpenings --out $ReferenceOutput
```

Recalculate all public tables without a GPU, ROM, or checkpoint:

```powershell
python tools/analyze_pong_behaviour.py --root docs/evidence/issue-57/formal/behaviour-formal-v1 --references docs/evidence/issue-57/formal/reference-policies-v1 --out $AnalysisOutput
```

The analysis needs NumPy. Figure construction additionally needs Matplotlib:

```powershell
python tools/build_pong_result_artifacts.py
```

The last command rebuilds figures and the marked formal-results section of the
English report from the repository's audited data. Scientific figures preserve
the actual per-run counts; no best-run filtering or test-based checkpoint choice
is performed. Regenerate the PDF only after updating the report and its table captions.

## Artifact inventory and scope

- `docs/evidence/issue-57/weight-handoff.json`: supplied model provenance.
- `pilot/`: seed-1 pilot, numerical backend comparisons and 16k learner checks.
- `formal/behaviour-formal-v1/`: protocol, source hashes, all search/training/game records.
- `formal/reference-policies-v1/`: 600 unchanged-policy reference games.
- `formal/analysis/`: recalculated matrix, paired contrasts, cost and search curves.
- `formal/retrieval-audit.json`: public archive digest and 45 learned-model checks.
- `docs/evidence/issue-56/`: 100-family causal study, 64 forks and video diagnostic.
- `docs/evidence/issue-25/`: distinct single-player opening study and its negative result.

The learned-model archive is retained outside Git with SHA-256
`6ff49c31bfa7c10e0123452e33cc405a976c269baad3c98b769ccd75d5154c2a`.
It contains the frozen selectors and their records. Request it from the study
custodian, or recreate it using the fixed formal command. ROMs and weights are
excluded from repository commits.

The formal run uses 85,125,899 actual frames including reference evaluation.
Separate work uses 102,628 pilot frames, 2,180,769 causal frames, 1,964 independent
causal replay frames and 2,053,772 legacy-study frames; the three 16k engineering
learner runs also have separate measured costs. CPU parallel workers performed
the formal simulation and learning; GPU replay diagnostics are a separate check.
Worker memory was inspected during execution, but no continuous peak-memory
instrumentation was enabled. Process elapsed times and sampled observations must
not be relabeled as GPU time or exact peak RSS.
