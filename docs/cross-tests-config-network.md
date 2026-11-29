# Issue #9 — independent config and network verification

Author: 2260032112 黄俊皓, who implemented neither `config.py` (Issue #1,
沈坤龙) nor `network.py` (Issue #2, 陈博文). This satisfies the
"written by a non-implementer" rule for X-01.

Base: main `d1af1f5`. No production code is changed by this branch: the change
is one test file and this document.

## Acceptance coverage

| Issue #9 requirement | Evidence |
|---|---|
| `config`: every default equals the paper value (against `docs/architecture.md`) | All 32 fields of the five specs are asserted against an explicit expected table (section 7 of the architecture doc plus Methods for `EnvSpec`); derived values are checked too: `obs_shape == (4, 84, 84)`, `total_frames == 10,000,000`, `replay_start_steps == 12,500` |
| `config`: unknown field raises; both override spellings are equivalent; `action_repeat` mismatch raises | `gamma=0.9` equals `algo.gamma=0.9`; `bogus`, `algo.bogus`, `nosuch.gamma` all raise `ValueError`; bare `action_repeat` is rejected as ambiguous; `env.action_repeat=2` and `algo.action_repeat=2` both raise `AssertionError` |
| `network`: forward shape `(2,4,84,84) → (2,n)` | Checked for `n ∈ {2, 4, 6, 18}` |
| `network`: uint8 and equivalent float agree (normalisation location) | `net(x_uint8) == net(x_uint8.float())` exactly (`rtol=0, atol=0`); feeding already-scaled `x/255` changes the output, which proves the division happens inside `forward` and only once |
| `network`: parameter count within 1.7M ±5% | Exact analytic count per action space: `1,684,128 + 513·n`; `n=6` gives **1,687,206**, i.e. 0.75% below 1.7M |

## What the author's tests do not cover

`tests/test_config_network_runner.py` was written by the network author and its
own header says it is "not a substitute for non-author review". It pins six
defaults, one forward shape and one uint8/float comparison. This file adds:

| Test | What it pins beyond the author's file |
|---|---|
| `test_defaults_match_documented_paper_values` | Every field of `EnvSpec`, `RunConfig`, `EvalSpec` and `RunSpec`, not just six `OptimSpec`/`AlgoSpec` values; also the derived frame/step conversions |
| `test_architecture_doc_lists_every_documented_default_field` | Documentation drift: every field named in the section-7 table must be pinned by this file (parsed from the Markdown, not copied) |
| `test_override_forms_are_equivalent_and_errors_are_loud` | Qualified-vs-bare equivalence for a second spec; ambiguous bare key (`action_repeat` lives in both `EnvSpec` and `AlgoSpec`); error *types* (`ValueError` for typos, `AssertionError` for the cross-field invariant) |
| `test_override_type_coercion_and_immutability` | `"64"`/`"1e-3"`/`"true"`/`"null"` coercion; refusal to truncate `1.5` or accept `True` as an int; frozen-dataclass immutability and `with_overrides` purity |
| `test_network_shapes_and_parameter_count` | Four action spaces instead of one, with the analytic layer-by-layer parameter formula written out |
| `test_network_normalises_once_and_backpropagates` | The *negative* case: double normalisation must change the output; gradient path through the uint8 cast; parameters stay on CPU |

## Clarifications

**Parameter formula.** From the paper's layer list: `conv 32@8x8/s4`
(8·8·4·32 + 32), `conv 64@4x4/s2` (4·4·32·64 + 64), `conv 64@3x3/s1`
(3·3·64·64 + 64), `FC 512` (64·7·7·512 + 512) → 1,684,128 fixed parameters, plus
`512·n + n` in the output layer. For Pong's six actions that is 1,687,206, which
matches the value quoted in the issue and in Issue #2.

**Section-7 completeness.** The defaults table lists the paper values. Three
defaults are documented outside it on purpose: `AlgoSpec.action_repeat` in the
frame/step conventions of section 3, `EvalSpec.every_frames` in section 8 as a
declared assumption, and `EvalSpec.max_episode_frames` via the five-minute cap
in `deviations.md` D12. The documentation test therefore checks
"table → tests" (no tabled field escapes verification) rather than demanding
that the table list all 32 fields.

**Why `action_repeat` is special.** It is the only field name shared by two
specs, so it doubles as the ambiguity test: a bare override must fail rather
than silently patching one spec. The cross-field invariant itself is an
`assert` in `RunConfig.__post_init__`, so its failure type is `AssertionError`,
not `ValueError` — the test pins both behaviours.

**Int coercion is strict by design.** `"1.5"` and `True` are rejected rather
than truncated, because a truncated batch size or seed would silently change an
experiment. `"null"`/`"none"` map to `None` for the `float | None` field
(`OptimSpec.grad_clip_norm`).

## Reproduction and result

```bash
conda env create -f environment.yml        # name: miae01-dqn
conda activate miae01-dqn
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m pip install -r requirements-test.txt
python -m pytest -q tests/test_config_network_cross.py
python -m pytest -q                        # whole suite
```

| Item | Value |
|---|---|
| Python | 3.12.16 |
| torch | 2.4.1+cpu |
| numpy / gymnasium / ale-py | 2.5.4 / 1.0.0 / 0.10.1 |
| OS / CPU | Windows, Ryzen 7 7800X3D |

Verified on 2026-11-29:

- `pytest -q tests/test_config_network_cross.py` → **6 passed in 1.78 s**
- `pytest -q` (whole suite) → **110 passed in 91.74 s**, no skips and no
  expected failures; a second run with `-rs` confirmed **110 passed in 92.96 s**.
  `main` at `d1af1f5` has 104 tests, so this branch adds 6 and changes none.

## Test scope

This file verifies the configuration contract (defaults, override surface,
immutability) and the network's shape/parameter/normalisation contract. It does
not re-derive the optimiser update rule, the target-network synchronisation or
the trainer loop — those belong to X-03, X-04 and X-05 respectively. The
architecture table is parsed but not enforced as a formatting contract: a
reformat that keeps the field names continues to pass.
