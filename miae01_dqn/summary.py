"""Traceable result aggregation for completed runs (Issue #28).

The command reads the raw run directories under ``runs/`` and writes a
machine-readable summary, per-seed and learning-curve CSVs, a Markdown report
and a learning-curve figure.  It never re-runs training and never reads a
checkpoint: the final checkpoint stays outside Git and only its recorded
SHA-256 is reported.

Usage::

    python -m miae01_dqn.summary \
        --runs-dir runs \
        --output-dir docs/evidence/issue-28 \
        --capacity 200000 \
        --seeds 1,2,3

The main table is computed from each seed's final 30-game mean.  The across-seed
value is the mean of those seed means and the *sample* standard deviation
(``ddof=1``).  A missing seed, an unfinished run, a final evaluation that is not
30 games, or a configuration mismatch is reported explicitly instead of being
silently dropped.  Capacity-ablation rows are paired by seed against the
reference capacity.  The default report leaves the failure-search section
explicitly unavailable; ``--failure-search-root docs/evidence/pong-imitation``
opt-in verifies the archived #25/#26 search evidence and records its
matched-budget counts, trial replay list and chart.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

DEFAULT_CAPACITY = 200_000
DEFAULT_SEEDS = (1, 2, 3)
PRIMARY_TRAINING_FRAMES = 10_000_000
DEFAULT_BUDGET_POINTS = (PRIMARY_TRAINING_FRAMES, 20_000_000)
DEFAULT_OUTPUT_DIR = Path("docs/evidence/issue-28")
PAPER_DQN_MEAN = 18.9
PAPER_DQN_STD = 1.3
HUMAN_MEAN = 9.3
RANDOM_MEAN = -20.7
REQUIRED_EVAL_GAMES = 30


class RunValidationError(ValueError):
    """A run exists but cannot contribute to the final comparison."""


@dataclass(frozen=True)
class RunRecord:
    """One completed run, with statistics recomputed from its raw scores."""

    path: Path
    seed: int
    capacity: int
    agent_steps: int
    frames: int
    final_frame: int
    games: int
    final_mean: float
    final_population_std: float
    normalized: float | None
    wall_clock_s: float
    rss_bytes: int | None
    checkpoint_sha256: str | None
    evaluation_frames: tuple[int, ...]
    evaluation_means: tuple[float, ...]
    evaluation_stds: tuple[float, ...]
    config: dict[str, Any] = field(repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "capacity": self.capacity,
            "run_dir": str(self.path),
            "agent_steps": self.agent_steps,
            "frames": self.frames,
            "final_frame": self.final_frame,
            "games": self.games,
            "final_mean": self.final_mean,
            "final_population_std": self.final_population_std,
            "normalized": self.normalized,
            "wall_clock_s": self.wall_clock_s,
            "rss_bytes": self.rss_bytes,
            "checkpoint_sha256": self.checkpoint_sha256,
            "evaluation_frames": list(self.evaluation_frames),
            "evaluation_means": list(self.evaluation_means),
            "evaluation_stds": list(self.evaluation_stds),
        }


@dataclass(frozen=True)
class _Candidate:
    path: Path
    config: dict[str, Any]
    result: dict[str, Any] | None
    progress: dict[str, Any] | None
    failure: dict[str, Any] | None

    @property
    def seed(self) -> int:
        return int(self.config["run"]["seed"])

    @property
    def capacity(self) -> int:
        return int(self.config["algo"]["replay_capacity"])

    @property
    def nominal_frames(self) -> int | None:
        try:
            return int(self.config["algo"]["total_agent_steps"]) * int(
                self.config["algo"]["action_repeat"]
            )
        except (KeyError, TypeError, ValueError):
            return None

    @property
    def status(self) -> str:
        if self.result is not None:
            return str(self.result.get("status", "missing-status"))
        return "incomplete"

    @property
    def reported_steps(self) -> int | None:
        if self.result is not None:
            value = self.result.get("train", {}).get("agent_steps")
            if value is not None:
                return int(value)
        if self.progress is not None:
            value = self.progress.get("agent_steps")
            if value is not None:
                return int(value)
        return None


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = _read_json(path)
    if not isinstance(value, dict):
        raise RunValidationError(f"{path} must contain a JSON object")
    return value


def _scan_candidates(runs_dir: Path) -> list[_Candidate]:
    candidates: list[_Candidate] = []
    for path in sorted(Path(runs_dir).iterdir()):
        if not path.is_dir() or not (path / "config.json").is_file():
            continue
        try:
            config = _read_json(path / "config.json")
            int(config["run"]["seed"])
            int(config["algo"]["replay_capacity"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        candidates.append(
            _Candidate(
                path=path,
                config=config,
                result=_optional_json(path / "result.json"),
                progress=_optional_json(path / "progress.json"),
                failure=_optional_json(path / "failure.json"),
            )
        )
    return candidates


def _read_evaluations(run_dir: Path) -> list[Any]:
    path = run_dir / "evaluations.json"
    if not path.is_file():
        raise RunValidationError(f"{run_dir.name}: evaluations.json is missing or empty")
    evaluations = _read_json(path)
    if not isinstance(evaluations, list) or not evaluations:
        raise RunValidationError(f"{run_dir.name}: evaluations.json is missing or empty")
    return evaluations


def _strict_stats(scores: Sequence[float], context: str) -> tuple[float, float]:
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            mean = float(np.mean(scores))
            population_std = float(np.std(scores))
    except (OverflowError, ValueError, FloatingPointError) as exc:
        raise RunValidationError(f"{context}: 无法计算均值/标准差 ({exc})") from exc
    if not math.isfinite(mean) or not math.isfinite(population_std):
        raise RunValidationError(f"{context}: 均值或标准差非有限")
    return mean, population_std


def _recorded_number(value: Any, context: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RunValidationError(f"{context}: 记录的均值/标准差无效 ({exc})") from exc
    if not math.isfinite(number):
        raise RunValidationError(f"{context}: 记录的均值/标准差非有限")
    return number


def _recompute_final_statistics(
    candidate: _Candidate,
    evaluations: Sequence[Any] | None = None,
) -> tuple[dict[str, Any], tuple[int, ...], tuple[float, ...], tuple[float, ...]]:
    if candidate.result is None:
        raise RunValidationError(
            f"{candidate.path.name}: 训练未跑满（缺少 result.json）"
        )
    result = candidate.result
    if result.get("status") != "complete":
        raise RunValidationError(
            f"{candidate.path.name}: 训练未跑满（result status={result.get('status')!r}）"
        )

    try:
        train = result["train"]
        final = result["evaluation"]
        scores = [float(score) for score in final["scores"]]
        agent_steps = int(train["agent_steps"])
        frames = int(train["frames"])
        expected_steps = int(candidate.config["algo"]["total_agent_steps"])
        action_repeat = int(candidate.config["algo"]["action_repeat"])
        expected_frames = expected_steps * action_repeat
        expected_games = int(candidate.config["eval"]["episodes"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RunValidationError(f"{candidate.path.name}: incomplete run metadata ({exc})") from exc

    if agent_steps != expected_steps:
        raise RunValidationError(
            f"{candidate.path.name}: 训练未跑满 "
            f"({agent_steps}/{expected_steps} agent steps)"
        )
    if frames != expected_frames:
        raise RunValidationError(
            f"{candidate.path.name}: frame count {frames} != configured {expected_frames}"
        )
    if expected_games != REQUIRED_EVAL_GAMES:
        raise RunValidationError(
            f"{candidate.path.name}: configured final evaluation is {expected_games} games, "
            f"expected {REQUIRED_EVAL_GAMES}"
        )
    if len(scores) != REQUIRED_EVAL_GAMES:
        raise RunValidationError(
            f"{candidate.path.name}: final evaluation contains {len(scores)} games, "
            f"expected {REQUIRED_EVAL_GAMES}"
        )
    if not all(math.isfinite(score) for score in scores):
        raise RunValidationError(f"{candidate.path.name}: non-finite final score")

    final_frame = int(final.get("at_frame", -1))
    if final_frame != frames:
        raise RunValidationError(
            f"{candidate.path.name}: final evaluation frame {final_frame} != training frames {frames}"
        )

    mean, population_std = _strict_stats(scores, candidate.path.name)
    recorded_mean = final.get("mean")
    recorded_std = final.get("std")
    if recorded_mean is not None and not math.isclose(
        mean,
        _recorded_number(recorded_mean, candidate.path.name),
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise RunValidationError(
            f"{candidate.path.name}: recorded mean {recorded_mean} != recomputed {mean}"
        )
    if recorded_std is not None and not math.isclose(
        population_std,
        _recorded_number(recorded_std, candidate.path.name),
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise RunValidationError(
            f"{candidate.path.name}: recorded std {recorded_std} != recomputed {population_std}"
        )

    if evaluations is None:
        evaluations_path = candidate.path / "evaluations.json"
        evaluations = _read_json(evaluations_path) if evaluations_path.is_file() else []
    if not isinstance(evaluations, list) or not evaluations:
        raise RunValidationError(f"{candidate.path.name}: evaluations.json is missing or empty")

    evaluation_frames: list[int] = []
    evaluation_means: list[float] = []
    evaluation_stds: list[float] = []
    for index, evaluation in enumerate(evaluations):
        try:
            frame = int(evaluation["at_frame"])
            game_scores = [float(score) for score in evaluation["scores"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise RunValidationError(
                f"{candidate.path.name}: evaluation round {index} is malformed"
            ) from exc
        if len(game_scores) != REQUIRED_EVAL_GAMES:
            raise RunValidationError(
                f"{candidate.path.name}: evaluation round {index} has "
                f"{len(game_scores)} games, expected {REQUIRED_EVAL_GAMES}"
            )
        if not all(math.isfinite(score) for score in game_scores):
            raise RunValidationError(
                f"{candidate.path.name}: evaluation round {index} has non-finite scores"
            )
        game_mean = _recorded_number(
            evaluation.get("mean"), f"{candidate.path.name} evaluation round {index}"
        )
        game_std = _recorded_number(
            evaluation.get("std"), f"{candidate.path.name} evaluation round {index}"
        )
        recomputed_mean, recomputed_std = _strict_stats(
            game_scores, f"{candidate.path.name} evaluation round {index}"
        )
        if not math.isclose(game_mean, recomputed_mean, rel_tol=0.0, abs_tol=1e-9):
            raise RunValidationError(
                f"{candidate.path.name}: evaluation round {index} mean does not match its scores"
            )
        if not math.isclose(game_std, recomputed_std, rel_tol=0.0, abs_tol=1e-9):
            raise RunValidationError(
                f"{candidate.path.name}: evaluation round {index} std does not match its scores"
            )
        evaluation_frames.append(frame)
        evaluation_means.append(game_mean)
        evaluation_stds.append(game_std)

    if evaluation_frames != sorted(evaluation_frames):
        raise RunValidationError(f"{candidate.path.name}: evaluation frames are not increasing")
    if evaluation_frames[-1] != frames:
        raise RunValidationError(
            f"{candidate.path.name}: last evaluation frame {evaluation_frames[-1]} != {frames}"
        )
    if not math.isclose(evaluation_means[-1], mean, rel_tol=0.0, abs_tol=1e-9):
        raise RunValidationError(
            f"{candidate.path.name}: final evaluation does not match result.json"
        )

    return final, tuple(evaluation_frames), tuple(evaluation_means), tuple(evaluation_stds)


def _load_record(
    candidate: _Candidate,
    evaluations: Sequence[Any] | None = None,
) -> RunRecord:
    final, evaluation_frames, evaluation_means, evaluation_stds = (
        _recompute_final_statistics(candidate, evaluations)
    )
    scores = [float(score) for score in final["scores"]]
    mean, final_population_std = _strict_stats(scores, candidate.path.name)
    normalized = final.get("normalized")
    if normalized is not None:
        normalized = float(normalized)
    wall_clock_s = candidate.result.get("wall_clock_s")
    if wall_clock_s is None:
        wall_clock_s = candidate.result["train"].get("wall_clock_s", float("nan"))
    rss_bytes = candidate.result.get("rss_bytes")
    if rss_bytes is not None:
        rss_bytes = int(rss_bytes)
    checkpoint_sha256 = None
    verification_path = candidate.path / "verification.json"
    if verification_path.is_file():
        verification = _read_json(verification_path)
        if isinstance(verification, dict):
            value = verification.get("checkpoint_sha256")
            if isinstance(value, str):
                checkpoint_sha256 = value
            peak = verification.get("observed_peak_rss_bytes")
            if peak is not None:
                rss_bytes = int(peak)
    return RunRecord(
        path=candidate.path,
        seed=candidate.seed,
        capacity=candidate.capacity,
        agent_steps=int(candidate.result["train"]["agent_steps"]),
        frames=int(candidate.result["train"]["frames"]),
        final_frame=int(final["at_frame"]),
        games=len(scores),
        final_mean=mean,
        final_population_std=final_population_std,
        normalized=normalized,
        wall_clock_s=float(wall_clock_s),
        rss_bytes=rss_bytes,
        checkpoint_sha256=checkpoint_sha256,
        evaluation_frames=evaluation_frames,
        evaluation_means=evaluation_means,
        evaluation_stds=evaluation_stds,
        config=candidate.config,
    )


def _config_differences(
    reference: dict[str, Any],
    other: dict[str, Any],
    prefix: str = "",
) -> list[str]:
    differences: list[str] = []
    if isinstance(reference, dict) and isinstance(other, dict):
        for key in sorted(set(reference) | set(other)):
            path = f"{prefix}.{key}" if prefix else key
            if path in {"run.seed", "run.run_name"}:
                continue
            if key not in reference:
                differences.append(f"{path}: missing in reference")
            elif key not in other:
                differences.append(f"{path}: missing in run")
            else:
                differences.extend(
                    _config_differences(reference[key], other[key], path)
                )
    elif reference != other:
        differences.append(f"{prefix}: {reference!r} != {other!r}")
    return differences


def _describe_incomplete(candidate: _Candidate) -> str:
    steps = candidate.reported_steps
    progress = f", {steps} agent steps recorded" if steps is not None else ""
    failure = candidate.failure
    if failure:
        progress += f", failure={failure.get('type', 'unknown')}"
    return f"{candidate.path.name} (status={candidate.status}{progress})"


def _select_records(
    candidates: Sequence[_Candidate],
    capacity: int,
    seeds: Sequence[int],
    *,
    required_frames: int | None = None,
    excluded_paths: Sequence[Path] = (),
) -> tuple[dict[int, RunRecord], list[str]]:
    warnings: list[str] = []
    records: dict[int, RunRecord] = {}
    excluded = {Path(path).resolve() for path in excluded_paths}
    for seed in seeds:
        matches = [
            candidate
            for candidate in candidates
            if candidate.seed == seed
            and candidate.capacity == capacity
            and Path(candidate.path).resolve() not in excluded
            and (
                required_frames is None
                or candidate.nominal_frames == required_frames
            )
        ]
        valid: list[RunRecord] = []
        incomplete: list[_Candidate] = []
        invalid_messages: list[str] = []
        for candidate in matches:
            try:
                valid.append(_load_record(candidate))
            except RunValidationError as exc:
                incomplete.append(candidate)
                invalid_messages.append(f"seed {seed}: {exc}")
        if not valid:
            # Only surface unfinished runs when they are the reason a seed is
            # absent.  A historical failed attempt next to a completed rerun
            # must not make --strict fail forever.
            warnings.extend(invalid_messages)
            if incomplete:
                details = "; ".join(_describe_incomplete(item) for item in incomplete)
                warnings.append(
                    f"seed {seed}: 没有可用的完整运行（{details}）；主表跳过该种子"
                )
            else:
                budget_text = (
                    f"、{_frame_label(required_frames)} 名义帧"
                    if required_frames is not None
                    else ""
                )
                warnings.append(
                    f"缺少种子 {seed}: 未找到容量 {capacity}{budget_text} 的完整运行目录"
                )
            continue
        if len(valid) > 1:
            chosen = max(valid, key=lambda record: record.path.stat().st_mtime)
            warnings.append(
                f"seed {seed}: 找到 {len(valid)} 个完整运行，选用最新的 "
                f"{chosen.path.name}；其余被忽略"
            )
            records[seed] = chosen
        else:
            records[seed] = valid[0]
    return records, warnings


def _check_config_consistency(
    records: dict[int, RunRecord],
) -> list[str]:
    if len(records) < 2:
        return []
    reference_seed = min(records)
    reference = records[reference_seed].config
    warnings: list[str] = []
    for seed in sorted(records):
        if seed == reference_seed:
            continue
        differences = _config_differences(reference, records[seed].config)
        if differences:
            shown = "; ".join(differences[:8])
            more = f"; (+{len(differences) - 8} more)" if len(differences) > 8 else ""
            warnings.append(
                f"配置不一致: seed {seed} 与 seed {reference_seed} 不同: {shown}{more}"
            )
    return warnings


def _aggregate_curve(
    records: dict[int, RunRecord],
) -> tuple[list[int], list[float | None], list[int]]:
    if not records:
        return [], [], []
    frame_sets = [set(record.evaluation_frames) for record in records.values()]
    common = sorted(set.intersection(*frame_sets))
    means: list[float | None] = []
    counts: list[int] = []
    by_seed = {
        seed: dict(zip(record.evaluation_frames, record.evaluation_means))
        for seed, record in records.items()
    }
    for frame in common:
        values = [by_seed[seed][frame] for seed in records]
        means.append(float(np.mean(values)))
        counts.append(len(values))
    return common, means, counts


def _sample_std(values: Iterable[float]) -> float | None:
    values = list(values)
    if len(values) < 2:
        return None
    if not all(math.isfinite(value) for value in values):
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        sample_std = float(np.std(values, ddof=1))
    return sample_std if math.isfinite(sample_std) else None


def _verdict(mean: float) -> str:
    # README's pre-registered rule: >9.3 supported; positive but below 9.3
    # partially supported; otherwise not supported.  Being above the random
    # baseline alone is not enough for the middle category.
    if mean > HUMAN_MEAN:
        return "supported: above professional human"
    if mean > 0:
        return "partially supported: positive but below professional human"
    if mean > RANDOM_MEAN:
        return "not supported: above random but not positive"
    return "not supported: at or below random"


def _paper_vs_ours(records: dict[int, RunRecord]) -> dict[str, Any]:
    seed_means = {seed: record.final_mean for seed, record in sorted(records.items())}
    values = list(seed_means.values())
    pooled_mean = float(np.mean(values)) if values else None
    pooled_std = _sample_std(values)
    normalized = (
        None
        if pooled_mean is None
        else 100.0 * (pooled_mean - RANDOM_MEAN) / (HUMAN_MEAN - RANDOM_MEAN)
    )
    return {
        "seeds": seed_means,
        "n_seeds": len(values),
        "mean": pooled_mean,
        "sample_std": pooled_std,
        "normalized": normalized,
        "verdict": None if pooled_mean is None else _verdict(pooled_mean),
        "paper": {
            "dqn_mean": PAPER_DQN_MEAN,
            "dqn_std": PAPER_DQN_STD,
            "human_mean": HUMAN_MEAN,
            "random_mean": RANDOM_MEAN,
            "normalized": 100.0
            * (PAPER_DQN_MEAN - RANDOM_MEAN)
            / (HUMAN_MEAN - RANDOM_MEAN),
        },
    }


def _failure_search_evidence(root: str | Path) -> dict[str, Any]:
    """Verify the archived Pong search evidence and summarize its spend window."""
    from tools.verify_pong_imitation_evidence import (
        plot_matched_search,
        read,
        verify_checksums,
        verify_search,
    )

    root = Path(root)
    formal = root / "formal"
    verify_checksums(root)
    stats = verify_search(root / "search", formal)
    record = read(root / "search" / "search.json")
    window = record["matched_spend"]["minimum_cumulative_actual_window"]
    budget = int(window["arms"]["uniform"]["frame_window"])
    arms: dict[str, Any] = {}
    trial_rows: list[dict[str, Any]] = []
    for name in ("uniform", "top_k"):
        arm = record["arms"][name]
        evidence = window["arms"][name]
        arms[name] = {
            "trials_recorded": stats[name]["trials"],
            "trials_included": int(evidence["trials_included"]),
            "frames": int(evidence["frames_counted"]),
            "unique_first_failures": int(
                evidence["deduplication"]["unique_failures"]
            ),
            "failure_start_sha256": list(evidence["failure_start_sha256"]),
        }
        for row in arm["trial_rows"]:
            trial_rows.append(
                {
                    "arm": name,
                    "ordinal": row.get("ordinal"),
                    "seed": row.get("seed"),
                    "case_id": row.get("case_id"),
                    "frames": row.get("frames"),
                    "prefix_steps": row.get("prefix_steps"),
                    "executed_prefix_json": json.dumps(
                        row.get("executed_prefix") or [], separators=(",", ":")
                    ),
                    "continuation_seed": row.get("continuation_seed"),
                    "status": row.get("status") or "",
                    "failure": "" if row.get("failure") is None else row.get("failure"),
                    "outcome": row.get("outcome") or "",
                    "actual_obs_sha256": row.get("actual_obs_sha256"),
                }
            )
    demo = read(root / "demo" / "replay.json")
    return {
        "available": True,
        "verified": True,
        "source": str(root / "search" / "search.json"),
        "frame_window": budget,
        "arms": arms,
        "trial_rows": trial_rows,
        "artifacts": {
            "search": str(root / "search" / "search.json"),
            "failure_pools": str(root / "search" / "failure-pools.json"),
            "scenarios": str(root / "search" / "scenarios.json"),
            "history": str(root / "search" / "history.json.gz"),
            "replay_metadata": str(root / "demo" / "replay.json"),
            "replay_video": str(root / "demo" / demo["path"]),
        },
        "replay": demo,
        "plot": plot_matched_search,
        "record": record,
    }


def _capacity_ablation(
    candidates: Sequence[_Candidate],
    reference_capacity: int,
    reference_steps: int | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    by_capacity: dict[int, dict[int, RunRecord]] = {}
    seen_capacities: set[int] = set()
    for candidate in candidates:
        seen_capacities.add(candidate.capacity)
        if candidate.result is None:
            continue
        try:
            record = _load_record(candidate)
        except RunValidationError:
            continue
        if reference_steps is not None and record.agent_steps != reference_steps:
            continue
        by_capacity.setdefault(record.capacity, {})[record.seed] = record

    reference = by_capacity.get(reference_capacity, {})
    other_capacities = sorted(capacity for capacity in by_capacity if capacity != reference_capacity)
    if not other_capacities:
        warnings.append(
            f"容量消融: 未找到 {reference_capacity} 以外的完整运行（依赖 Issue #27）"
        )
        return [], warnings

    rows: list[dict[str, Any]] = []
    for capacity in other_capacities:
        records = by_capacity[capacity]
        paired_seeds = sorted(set(reference) & set(records))
        if not paired_seeds:
            warnings.append(
                f"容量消融: capacity {capacity} 没有与 {reference_capacity} 配对的完整种子"
            )
            continue
        differences = [
            records[seed].final_mean - reference[seed].final_mean
            for seed in paired_seeds
        ]
        rows.append(
            {
                "capacity": capacity,
                "seeds": paired_seeds,
                "paired_seeds": len(paired_seeds),
                "mean_final_return": float(
                    np.mean([records[seed].final_mean for seed in paired_seeds])
                ),
                "mean_paired_difference": float(np.mean(differences)),
                "paired_differences": {
                    str(seed): float(difference)
                    for seed, difference in zip(paired_seeds, differences)
                },
                "mean_wall_clock_s": float(
                    np.mean([records[seed].wall_clock_s for seed in paired_seeds])
                ),
                "mean_rss_bytes": _mean_or_none(
                    [records[seed].rss_bytes for seed in paired_seeds]
                ),
            }
        )
    if not rows:
        warnings.append("容量消融: 没有可配对的容量组")
    return rows, warnings


def _mean_or_none(values: Sequence[int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return float(np.mean(present)) if present else None


def _frame_token_value(token: str | int | float) -> int:
    """Parse a nominal-frame value, accepting ``10M``/``20m``/``2500000``."""
    if isinstance(token, (int, float)):
        value = int(round(float(token)))
    else:
        text = str(token).strip().replace("_", "")
        if not text:
            raise ValueError("empty frame point")
        multiplier = 1
        suffix = text[-1].lower()
        if suffix == "m":
            multiplier = 1_000_000
            text = text[:-1]
        elif suffix == "k":
            multiplier = 1_000
            text = text[:-1]
        value = int(round(float(text) * multiplier))
    if value <= 0:
        raise ValueError(f"frame point must be positive, got {token!r}")
    return value


def _normalize_budget_points(points: Sequence[str | int | float]) -> tuple[int, int]:
    parsed = sorted({_frame_token_value(point) for point in points})
    if len(parsed) != 2:
        raise ValueError("training-budget comparison requires exactly two distinct frame points")
    return parsed[0], parsed[1]


def _parse_budget_points(value: str) -> tuple[int, int]:
    try:
        points = tuple(
            _frame_token_value(item) for item in value.split(",") if item.strip()
        )
        return _normalize_budget_points(points)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _frame_label(frame: int | str) -> str:
    frame = int(frame)
    if frame % 1_000_000 == 0:
        return f"{frame // 1_000_000}M"
    return str(frame)


def _resolve_budget_run(runs_dir: Path, selection: str | Path) -> Path:
    path = Path(selection)
    if path.is_dir():
        return path
    candidate = Path(runs_dir) / path
    if candidate.is_dir():
        return candidate
    return path


def _candidate_from_path(path: Path) -> _Candidate:
    config_path = path / "config.json"
    if not config_path.is_file():
        raise RunValidationError(f"{path}: 缺少 config.json")
    try:
        config = _read_json(config_path)
        int(config["run"]["seed"])
        int(config["algo"]["replay_capacity"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RunValidationError(f"{path.name}: config.json 无效 ({exc})") from exc
    return _Candidate(
        path=path,
        config=config,
        result=_optional_json(path / "result.json"),
        progress=_optional_json(path / "progress.json"),
        failure=_optional_json(path / "failure.json"),
    )


def _hardware_record(run_dir: Path) -> dict[str, Any]:
    environment = _optional_json(run_dir / "environment.json") or {}
    return {
        "device": environment.get("device"),
        "device_name": environment.get("device_name"),
        "torch": environment.get("torch"),
        "available_memory_bytes": environment.get("available_memory_bytes"),
    }


def _budget_point(
    run_dir: Path,
    frame: int,
    evaluations: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Return one exact-frame evaluation after checking its 30 raw scores."""
    if evaluations is None:
        evaluations = _read_evaluations(run_dir)
    if not isinstance(evaluations, list):
        raise RunValidationError(f"{run_dir.name}: evaluations.json 不是列表")
    matches: list[dict[str, Any]] = []
    for evaluation in evaluations:
        if not isinstance(evaluation, dict):
            continue
        try:
            at_frame = int(evaluation["at_frame"])
        except (KeyError, TypeError, ValueError):
            continue
        if at_frame == frame:
            matches.append(evaluation)
    if not matches:
        raise RunValidationError(
            f"{run_dir.name}: 缺少 {_frame_label(frame)} 名义帧的评测"
        )
    if len(matches) > 1:
        raise RunValidationError(
            f"{run_dir.name}: {_frame_label(frame)} 名义帧存在多个评测，无法唯一配对"
        )
    evaluation = matches[0]
    try:
        scores = [float(score) for score in evaluation["scores"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise RunValidationError(
            f"{run_dir.name}: {_frame_label(frame)} 名义帧评测缺少原始分数"
        ) from exc
    if len(scores) != REQUIRED_EVAL_GAMES:
        raise RunValidationError(
            f"{run_dir.name}: {_frame_label(frame)} 名义帧评测有 {len(scores)} 局，"
            f"需要 {REQUIRED_EVAL_GAMES} 局"
        )
    if not all(math.isfinite(score) for score in scores):
        raise RunValidationError(
            f"{run_dir.name}: {_frame_label(frame)} 名义帧评测含非有限分数"
        )
    context = f"{run_dir.name} {_frame_label(frame)} 名义帧评测"
    mean, population_std = _strict_stats(scores, context)
    recorded_mean = evaluation.get("mean")
    recorded_std = evaluation.get("std")
    if recorded_mean is not None and not math.isclose(
        mean, _recorded_number(recorded_mean, context), rel_tol=0.0, abs_tol=1e-9
    ):
        raise RunValidationError(
            f"{context}: 记录均值 {recorded_mean} != 重算 {mean}"
        )
    if recorded_std is not None and not math.isclose(
        population_std,
        _recorded_number(recorded_std, context),
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise RunValidationError(
            f"{context}: 记录标准差 {recorded_std} != 重算 {population_std}"
        )
    return {
        "frame": frame,
        "games": len(scores),
        "mean": mean,
        "population_std": population_std,
        "scores": scores,
    }


def _training_budget_comparison(
    runs_dir: Path,
    selections: Sequence[str | Path],
    points: Sequence[str | int | float],
    requested_seeds: Sequence[int] = (),
) -> tuple[dict[str, Any], list[str], dict[int, RunRecord]]:
    """Pair two nominal-frame evaluations inside each explicitly selected run."""
    first, second = _normalize_budget_points(points)
    warnings: list[str] = []
    runs: list[dict[str, Any]] = []
    prepared: list[tuple[dict[str, Any], _Candidate]] = []
    completed: dict[Path, RunRecord] = {}

    for selection in selections:
        run_dir = _resolve_budget_run(runs_dir, selection)
        entry: dict[str, Any] = {
            "selected": str(selection),
            "run_dir": str(run_dir),
            "seed": None,
            "capacity": None,
            "status": "invalid",
            "agent_steps": None,
            "frames": None,
            "hardware": None,
            "points": {},
            "point_errors": {},
            "paired_difference": None,
            "missing_points": [],
            "duplicate_seed": False,
            "error": None,
        }
        runs.append(entry)
        try:
            candidate = _candidate_from_path(run_dir)
        except (RunValidationError, OSError, json.JSONDecodeError) as exc:
            entry["error"] = str(exc)
            warnings.append(f"训练预算对比: {exc}")
            continue

        entry["seed"] = candidate.seed
        entry["capacity"] = candidate.capacity
        prepared.append((entry, candidate))

        try:
            entry["hardware"] = _hardware_record(run_dir)
        except (RunValidationError, OSError, json.JSONDecodeError) as exc:
            warnings.append(f"训练预算对比: {run_dir.name}: environment.json 无效 ({exc})")
        hardware = entry["hardware"] or {}
        if hardware.get("device_name") is None and hardware.get("device") is None:
            warnings.append(
                f"训练预算对比: {run_dir.name} 未记录硬件"
                "（environment.json 缺失或不含 device/device_name）"
            )

        # One parse per selected run: the complete-run validator and both point
        # checks share the same evaluations.json content.
        evaluations: list[Any] | None
        try:
            evaluations = _read_evaluations(run_dir)
        except (RunValidationError, OSError, json.JSONDecodeError):
            evaluations = None

        try:
            record = _load_record(candidate, evaluations)
        except RunValidationError as exc:
            entry["status"] = "incomplete"
            entry["error"] = str(exc)
            warnings.append(f"训练预算对比: {exc}")
        else:
            entry["status"] = "complete"
            entry["agent_steps"] = record.agent_steps
            entry["frames"] = record.frames
            completed[run_dir] = record

        for frame in (first, second):
            try:
                entry["points"][str(frame)] = _budget_point(
                    run_dir, frame, evaluations
                )
            except (RunValidationError, OSError, json.JSONDecodeError) as exc:
                entry["point_errors"][str(frame)] = str(exc)
                warnings.append(f"训练预算对比: {exc}")

        entry["missing_points"] = [
            frame for frame in (first, second) if str(frame) not in entry["points"]
        ]

    seed_groups: dict[int, list[dict[str, Any]]] = {}
    for entry, _candidate in prepared:
        seed_groups.setdefault(entry["seed"], []).append(entry)
    duplicate_seeds = sorted(
        seed for seed, entries in seed_groups.items() if len(entries) > 1
    )
    for seed in duplicate_seeds:
        entries = seed_groups[seed]
        names = ", ".join(entry["run_dir"] for entry in entries)
        warnings.append(
            f"训练预算对比: 种子 {seed} 被显式选择了 {len(entries)} 个运行"
            f"（{names}）；该种子已从聚合中排除"
        )
        for entry in entries:
            entry["duplicate_seed"] = True
            entry["paired_difference"] = None

    pairs: list[dict[str, Any]] = []
    for entry, _candidate in prepared:
        if entry["status"] != "complete":
            continue
        if entry["missing_points"]:
            warnings.append(
                f"训练预算对比: {entry['run_dir']}（seed {entry['seed']}）缺少 "
                f"{', '.join(_frame_label(frame) for frame in entry['missing_points'])} "
                "名义帧评测，无法配对"
            )
            continue
        if entry["duplicate_seed"]:
            continue
        first_point = entry["points"][str(first)]["mean"]
        second_point = entry["points"][str(second)]["mean"]
        difference = second_point - first_point
        if not math.isfinite(difference):
            entry["error"] = (
                f"{entry['run_dir']}: 配对差值非有限（{second_point} - {first_point}）"
            )
            warnings.append(f"训练预算对比: {entry['error']}")
            continue
        entry["paired_difference"] = float(difference)
        pairs.append(entry)

    differences = [
        entry["paired_difference"]
        for entry in pairs
        if entry["paired_difference"] is not None
        and math.isfinite(entry["paired_difference"])
    ]
    count = len(differences)
    paired_records = {
        entry["seed"]: completed[Path(entry["run_dir"])] for entry in pairs
    }
    later_mean = (
        math.fsum(entry["points"][str(second)]["mean"] / count for entry in pairs)
        if pairs else None
    )
    mean_difference: float | None = None
    if differences:
        with np.errstate(over="ignore", invalid="ignore"):
            mean_difference = float(np.mean(differences))
        if not math.isfinite(mean_difference):
            warnings.append("训练预算对比: 配对差值均值非有限，无法汇总")
            mean_difference = None
    sample_std = _sample_std(differences)
    if count == 0:
        warnings.append(
            "训练预算对比: 没有同时具备两个名义帧 30 局评测的完整运行，无法产生配对差值"
        )
    elif count == 1:
        warnings.append(
            "训练预算对比: 只有 1 个完整配对种子，无法计算样本标准差（ddof=1）"
        )

    paired_seeds = {entry["seed"] for entry in pairs}
    requested = sorted({int(seed) for seed in requested_seeds})
    missing_paired_seeds = [
        seed for seed in requested if seed not in paired_seeds
    ]
    if missing_paired_seeds:
        warnings.append(
            f"训练预算对比: 请求种子 {missing_paired_seeds} 没有完整配对结果"
        )

    hardware_records: list[dict[str, Any]] = []
    for entry in runs:
        hardware = entry["hardware"]
        if not hardware:
            continue
        if hardware.get("device_name") is None and hardware.get("device") is None:
            continue
        if hardware not in hardware_records:
            hardware_records.append(hardware)

    comparison = {
        "requested_points": [first, second],
        "requested_seeds": requested,
        "runs": runs,
        "paired_seeds": [entry["seed"] for entry in pairs],
        "missing_paired_seeds": missing_paired_seeds,
        "duplicate_seeds": duplicate_seeds,
        "n_pairs": count,
        "per_seed_paired_differences": {
            str(entry["seed"]): entry["paired_difference"] for entry in pairs
        },
        "mean_paired_difference": mean_difference,
        "sample_std_paired_difference": sample_std,
        "later_mean": later_mean,
        "later_minus_human": later_mean - HUMAN_MEAN if later_mean is not None else None,
        "later_minus_paper_dqn": later_mean - PAPER_DQN_MEAN if later_mean is not None else None,
        "hardware": hardware_records,
    }
    return comparison, warnings, paired_records


def _budget_csv_rows(comparison: dict[str, Any]) -> list[dict[str, Any]]:
    first, second = comparison["requested_points"]
    rows: list[dict[str, Any]] = []
    for entry in comparison["runs"]:
        hardware = entry["hardware"] or {}
        first_point = entry["points"].get(str(first), {})
        second_point = entry["points"].get(str(second), {})
        notes = entry["error"] or ""
        if entry["point_errors"]:
            joined = "; ".join(
                f"{_frame_label(frame)}: {message}"
                for frame, message in entry["point_errors"].items()
            )
            notes = f"{notes}; {joined}".strip("; ")
        rows.append(
            {
                "seed": entry["seed"],
                "run_dir": entry["run_dir"],
                "capacity": entry["capacity"],
                "status": entry["status"],
                "duplicate_seed": entry.get("duplicate_seed", False),
                "device": hardware.get("device"),
                "device_name": hardware.get("device_name"),
                "first_frame": first,
                "first_games": first_point.get("games"),
                "first_mean": first_point.get("mean"),
                "first_population_std": first_point.get("population_std"),
                "second_frame": second,
                "second_games": second_point.get("games"),
                "second_mean": second_point.get("mean"),
                "second_population_std": second_point.get("population_std"),
                "paired_difference": entry["paired_difference"],
                "missing_points": ";".join(str(point) for point in entry["missing_points"]),
                "notes": notes,
            }
        )
    return rows


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "—"
        return f"{value:.{digits}f}"
    return str(value)


def _markdown(
    summary: dict[str, Any],
) -> str:
    lines: list[str] = [
        f"# Pong {summary['capacity'] // 1000}k 结果汇总",
        "",
        f"生成时间（UTC）：`{summary['generated_at_utc']}`",
        f"扫描目录：`{summary['runs_dir']}`",
        f"参考容量：`{summary['capacity']}`｜请求种子：`{summary['seeds_requested']}`"
        f"｜实际种子：`{summary['seeds_present']}`",
        "",
    ]
    warnings = summary["warnings"]
    if warnings:
        lines.extend(["## 需要处理", ""])
        lines.extend(f"- {warning}" for warning in warnings)
        lines.append("")

    ours = summary["paper_vs_ours"]
    lines.extend(
        [
            "## Paper vs Ours",
            "",
            "| 项目 | 最终 30 局原始分 | 种子数 | 说明 |",
            "|---|---:|---:|---|",
            f"| 论文 DQN | {PAPER_DQN_MEAN:.1f} ± {PAPER_DQN_STD:.1f} | — | Extended Data Table 2 |",
            f"| **本复现** | **{_fmt(ours['mean'])} ± {_fmt(ours['sample_std'])}** "
            f"| {ours['n_seeds']} | 种子均值的均值 ± 样本标准差（ddof=1） |",
            f"| 专业人类 | {HUMAN_MEAN:.1f} | — | 论文基线 |",
            f"| 随机策略 | {RANDOM_MEAN:.1f} | — | 论文基线 |",
            "",
            f"人类归一化分数：**{_fmt(ours['normalized'], 1)}%**"
            f"（论文 DQN：{_fmt(ours['paper']['normalized'], 1)}%）；"
            f"预注册判定：**{ours['verdict'] or '—'}**。",
            "",
            "## 逐种子最终结果",
            "",
            "| Seed | 运行目录 | 最终帧 | 局数 | 最终均值 | 总体标准差 | 归一化 | 耗时 (s) | 峰值 RSS (GiB) | 检查点 SHA-256 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for record in summary["records"]:
        sha = record["checkpoint_sha256"]
        sha_text = f"`{sha[:12]}…`" if sha else "未记录"
        rss = (
            f"{record['rss_bytes'] / 2**30:.2f}"
            if record["rss_bytes"] is not None
            else "—"
        )
        lines.append(
            f"| {record['seed']} | `{record['run_dir']}` | {record['final_frame']} "
            f"| {record['games']} | {_fmt(record['final_mean'])} "
            f"| {_fmt(record['final_population_std'])} "
            f"| {_fmt(record['normalized'], 1)}% | {_fmt(record['wall_clock_s'], 1)} "
            f"| {rss} | {sha_text} |"
        )
    if not summary["records"]:
        lines.append("| — | 没有可用运行 | — | — | — | — | — | — | — | — |")

    lines.extend(["", "## 学习曲线", ""])
    if summary["records"]:
        lines.append(
            "![每种子与跨种子评测曲线](learning_curve.png)"
        )
        lines.append("")
        lines.append(
            "曲线按每 1M 名义训练帧的 30 局评测均值绘制；"
            "阴影/误差条为跨种子样本标准差。"
        )
    else:
        lines.append("没有可用运行，未生成学习曲线。")

    lines.extend(["", "## 容量消融", ""])
    if summary["capacity_ablation"]:
        lines.extend(
            [
                "| 容量 | 配对种子 | 最终均值 | 配对差值（相对参考容量） | 平均耗时 (s) | 平均峰值 RSS (GiB) |",
                "|---:|---|---:|---:|---:|---:|",
            ]
        )
        for row in summary["capacity_ablation"]:
            rss = (
                f"{row['mean_rss_bytes'] / 2**30:.2f}"
                if row["mean_rss_bytes"] is not None
                else "—"
            )
            paired = ", ".join(str(seed) for seed in row["seeds"])
            lines.append(
                f"| {row['capacity']} | {paired} | {_fmt(row['mean_final_return'])} "
                f"| {_fmt(row['mean_paired_difference'])} "
                f"| {_fmt(row['mean_wall_clock_s'], 1)} | {rss} |"
            )
    else:
        lines.append(
            "未接入：没有 50k/100k 的完整配对运行；该部分依赖 Issue #27。"
        )

    budget = summary.get("training_budget_comparison")
    if budget is not None:
        first, second = budget["requested_points"]
        first_label = _frame_label(first)
        second_label = _frame_label(second)
        lines.extend(
            [
                "",
                f"## 训练预算对比（{first_label} vs {second_label} 名义帧）",
                "",
                "仅比较显式选择的运行；同一运行的两个名义帧评测必须各有 "
                f"{REQUIRED_EVAL_GAMES} 局原始分数。配对差值为 "
                f"{second_label} 均值减去 {first_label} 均值。",
                "",
                f"| Seed | 运行目录 | 实际硬件 | {first_label} 均值（局数） "
                f"| {second_label} 均值（局数） | 配对差值 | 状态 |",
                "|---:|---|---|---:|---:|---:|---|",
            ]
        )
        for entry in budget["runs"]:
            first_point = entry["points"].get(str(first), {})
            second_point = entry["points"].get(str(second), {})
            hardware = entry["hardware"] or {}
            hardware_text = (
                hardware.get("device_name")
                or hardware.get("device")
                or "未记录"
            )
            if entry["status"] == "invalid":
                status = "无效"
            elif entry.get("duplicate_seed"):
                status = "重复种子（已排除）"
            elif entry["status"] == "incomplete":
                status = "未完成"
            elif entry["missing_points"]:
                status = "缺少 " + ", ".join(
                    _frame_label(frame) for frame in entry["missing_points"]
                )
            elif entry["paired_difference"] is None:
                status = "未配对"
            else:
                status = "完整"
            seed = entry["seed"] if entry["seed"] is not None else "—"
            first_text = (
                f"{_fmt(first_point.get('mean'))}（{first_point.get('games')}）"
                if first_point
                else "—"
            )
            second_text = (
                f"{_fmt(second_point.get('mean'))}（{second_point.get('games')}）"
                if second_point
                else "—"
            )
            lines.append(
                f"| {seed} | `{entry['run_dir']}` | {hardware_text} "
                f"| {first_text} | {second_text} "
                f"| {_fmt(entry['paired_difference'])} | {status} |"
            )
        lines.append("")
        if budget["n_pairs"] == 0:
            lines.append("没有可用的完整配对结果。")
        else:
            lines.append(
                f"配对差值：均值 **{_fmt(budget['mean_paired_difference'])}**，"
                f"样本标准差 **{_fmt(budget['sample_std_paired_difference'])}**"
                f"（ddof=1，n={budget['n_pairs']}）。"
            )
            if budget["sample_std_paired_difference"] is None:
                lines.append("仅 1 个完整配对种子，无法计算样本标准差。")
            lines.extend([
                f"{second_label} 配对种子均值 **{_fmt(budget['later_mean'])}**，"
                f"与专业人类基线差 **{_fmt(budget['later_minus_human'])}**，"
                f"与论文 DQN 差 **{_fmt(budget['later_minus_paper_dqn'])}**。",
                "",
                "![训练预算实验的逐种子学习曲线](training_budget_learning_curve.png)",
            ])
        if budget.get("duplicate_seeds"):
            lines.append(
                "重复选中的种子已从聚合排除："
                + ", ".join(str(seed) for seed in budget["duplicate_seeds"])
                + "。"
            )
        if budget.get("missing_paired_seeds"):
            lines.append(
                "请求但缺少完整配对结果的种子："
                + ", ".join(str(seed) for seed in budget["missing_paired_seeds"])
                + "。"
            )
        if budget["hardware"]:
            hardware_texts = []
            for hardware in budget["hardware"]:
                text = hardware.get("device_name") or hardware.get("device")
                if text:
                    hardware_texts.append(str(text))
            if hardware_texts:
                lines.append("")
                lines.append("实际硬件：" + "；".join(hardware_texts) + "。")

    lines.extend(["", "## 失败搜索", ""])
    search = summary["failure_search"]
    if not search.get("available"):
        lines.append(f"未接入：{search['reason']}")
    else:
        lines.extend(
            [
                f"已验证归档：`{search['source']}`；共同累计预算 "
                f"{search['frame_window']:,} 帧。仅计入完整 trial 与确认首分失效。",
                "",
                "| 搜索臂 | 纳入 trial | 实际帧数 | 独特首分失效 |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, label in (("uniform", "均匀"), ("top_k", "代理排序")):
            arm = search["arms"][name]
            lines.append(
                f"| {label} | {arm['trials_included']}/{arm['trials_recorded']} "
                f"| {arm['frames']:,} | {arm['unique_first_failures']} |"
            )
        replay = search["replay"]
        lines.extend(
            [
                "",
                "![等预算失败搜索](pong-search-matched-budget.png)",
                "",
                f"逐 trial 回放清单：`pong-search-trials.csv`。"
                f"示范回放：`{replay['path']}`（{replay['score']['left']}–"
                f"{replay['score']['right']}，case `{replay['case_id']}`）。",
                "",
                "原始归档：`search.json`、`failure-pools.json`、`scenarios.json`、"
                "`history.json.gz` 位于 `docs/evidence/pong-imitation/search/`；"
                "可用 `python -m tools.verify_pong_imitation_evidence` 重算。",
            ]
        )
    lines.extend(
        [
            "",
            "## 产物",
            "",
            "- `summary.json`：机器可读的完整汇总与警告",
            "- `per_seed.csv`：逐种子最终结果",
            "- `learning_curve_per_seed.csv`：每种子逐轮评测",
            "- `learning_curve_aggregate.csv`：共同评测帧上的跨种子均值与样本标准差",
            "- `learning_curve.png`：学习曲线图",
        ]
    )
    if summary.get("training_budget_comparison") is not None:
        lines.append("- `training_budget_comparison.csv`：显式选择的训练预算配对明细")
    if summary["failure_search"].get("available"):
        lines.append("- `pong-search-matched-budget.png`：等预算失败搜索对照图")
        lines.append("- `pong-search-trials.csv`：逐 trial 回放清单")
    lines.append("")
    return "\n".join(lines)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _plot_learning_curve(
    records: dict[int, RunRecord],
    aggregate_frames: Sequence[int],
    aggregate_means: Sequence[float | None],
    aggregate_counts: Sequence[int],
    output_path: Path,
    capacity: int,
    *,
    title: str | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b"]
    for index, (seed, record) in enumerate(sorted(records.items())):
        axis.plot(
            np.asarray(record.evaluation_frames) / 1e6,
            record.evaluation_means,
            marker="o",
            markersize=3,
            linewidth=1.3,
            color=colors[index % len(colors)],
            label=f"seed {seed}",
        )
    if records and len(records) >= 2:
        common_indices = [index for index, count in enumerate(aggregate_counts) if count >= 2]
        x = [aggregate_frames[index] / 1e6 for index in common_indices]
        means = [aggregate_means[index] for index in common_indices]
        stds: list[float] = []
        by_seed = {
            seed: dict(zip(record.evaluation_frames, record.evaluation_means))
            for seed, record in records.items()
        }
        for index in common_indices:
            frame = aggregate_frames[index]
            values = [by_seed[seed][frame] for seed in records]
            stds.append(float(np.std(values, ddof=1)))
        axis.errorbar(
            x,
            means,
            yerr=stds,
            marker="s",
            markersize=3,
            linewidth=2,
            capsize=3,
            color="black",
            label=f"seed mean ± sample std (n={len(records)})",
        )
    axis.axhline(HUMAN_MEAN, color="#2ca02c", linestyle="--", linewidth=1,
                 label=f"professional human ({HUMAN_MEAN})")
    axis.axhline(PAPER_DQN_MEAN, color="#ff7f0e", linestyle=":", linewidth=1,
                 label=f"paper DQN ({PAPER_DQN_MEAN})")
    axis.axhline(RANDOM_MEAN, color="#7f7f7f", linestyle="-.", linewidth=1,
                 label=f"random ({RANDOM_MEAN})")
    axis.set_xlabel("Nominal training frames (millions)")
    axis.set_ylabel("Evaluation raw return (30 games)")
    axis.set_title(title or f"Pong {capacity // 1000}k evaluation learning curve")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def build_summary(
    runs_dir: str | Path,
    output_dir: str | Path,
    *,
    capacity: int = DEFAULT_CAPACITY,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    budget_runs: Sequence[str | Path] = (),
    budget_points: Sequence[str | int | float] = DEFAULT_BUDGET_POINTS,
    failure_search_root: str | Path | None = None,
) -> dict[str, Any]:
    """Read completed runs and write the Issue #28 artifacts.

    Passing ``budget_runs`` enables the opt-in Issue #41 training-budget
    comparison.  Each explicitly selected run is paired at ``budget_points``
    within that same run; the default summary is unchanged when no run is
    selected.  Passing ``failure_search_root`` verifies the archived
    Issue #25/#26 search evidence and writes its matched-budget chart and
    trial list alongside the summary.

    Returns the same dictionary that is written to ``summary.json``.
    """
    runs_path = Path(runs_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    candidates = _scan_candidates(runs_path)
    selections: tuple[str | Path, ...] = ()
    if budget_runs:
        selections = (
            (budget_runs,)
            if isinstance(budget_runs, (str, Path))
            else tuple(budget_runs)
        )
    excluded_budget_paths = [
        _resolve_budget_run(runs_path, selection) for selection in selections
    ]
    records, warnings = _select_records(
        candidates,
        capacity,
        seeds,
        required_frames=PRIMARY_TRAINING_FRAMES,
        excluded_paths=excluded_budget_paths,
    )
    warnings.extend(_check_config_consistency(records))

    reference_steps = (
        next(iter(records.values())).agent_steps if records else None
    )
    ablation_rows, ablation_warnings = _capacity_ablation(
        candidates, capacity, reference_steps
    )
    warnings.extend(ablation_warnings)

    budget_comparison: dict[str, Any] | None = None
    budget_records: dict[int, RunRecord] = {}
    if selections:
        budget_comparison, budget_warnings, budget_records = _training_budget_comparison(
            runs_path,
            selections,
            budget_points,
            requested_seeds=seeds,
        )
        warnings.extend(budget_warnings)

    failure_search: dict[str, Any] = {
        "available": False,
        "reason": "未选择 --failure-search-root；默认基线不内嵌失败搜索证据",
    }
    if failure_search_root is not None:
        evidence = _failure_search_evidence(failure_search_root)
        plot = evidence.pop("plot")
        raw_record = evidence.pop("record")
        plot(raw_record, output_path / "pong-search-matched-budget.png")
        _write_csv(
            output_path / "pong-search-trials.csv",
            evidence.pop("trial_rows"),
            [
                "arm",
                "ordinal",
                "seed",
                "case_id",
                "frames",
                "prefix_steps",
                "executed_prefix_json",
                "continuation_seed",
                "status",
                "failure",
                "outcome",
                "actual_obs_sha256",
            ],
        )
        failure_search = evidence

    missing = [seed for seed in seeds if seed not in records]
    if missing:
        warnings.append(
            f"主表缺少种子 {missing}（{len(records)}/{len(seeds)}）；"
            "样本标准差至少需要 2 个种子，最终验收需要 3 个"
        )

    curve_frames, curve_means, curve_counts = _aggregate_curve(records)
    paper = _paper_vs_ours(records)
    generated_at = datetime.now(timezone.utc).isoformat()
    summary: dict[str, Any] = {
        "generated_at_utc": generated_at,
        "runs_dir": str(runs_path),
        "output_dir": str(output_path),
        "capacity": capacity,
        "seeds_requested": list(seeds),
        "seeds_present": sorted(records),
        "records": [records[seed].as_dict() for seed in sorted(records)],
        "paper_vs_ours": paper,
        "learning_curve": {
            "frames": list(curve_frames),
            "mean": list(curve_means),
            "n_seeds": list(curve_counts),
        },
        "capacity_ablation": ablation_rows,
        "failure_search": failure_search,
        "warnings": warnings,
    }
    if budget_comparison is not None:
        summary["training_budget_comparison"] = budget_comparison

    # Machine-readable summary first, then the human-readable artifacts.
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    per_seed_rows = []
    for seed in sorted(records):
        record = records[seed].as_dict()
        per_seed_rows.append(record)
    _write_csv(
        output_path / "per_seed.csv",
        per_seed_rows,
        [
            "seed",
            "capacity",
            "run_dir",
            "agent_steps",
            "frames",
            "final_frame",
            "games",
            "final_mean",
            "final_population_std",
            "normalized",
            "wall_clock_s",
            "rss_bytes",
            "checkpoint_sha256",
        ],
    )

    curve_rows: list[dict[str, Any]] = []
    for seed in sorted(records):
        record = records[seed]
        for frame, mean, std in zip(
            record.evaluation_frames, record.evaluation_means, record.evaluation_stds
        ):
            curve_rows.append(
                {
                    "seed": seed,
                    "frame": frame,
                    "mean": mean,
                    "population_std": std,
                    "games": record.games,
                }
            )
    _write_csv(
        output_path / "learning_curve_per_seed.csv",
        curve_rows,
        ["seed", "frame", "mean", "population_std", "games"],
    )

    aggregate_rows = []
    for frame, mean, count in zip(curve_frames, curve_means, curve_counts):
        values = [
            records[seed].evaluation_means[
                records[seed].evaluation_frames.index(frame)
            ]
            for seed in records
        ]
        aggregate_rows.append(
            {
                "frame": frame,
                "n_seeds": count,
                "mean": mean,
                "sample_std": _sample_std(values) if count >= 2 else None,
            }
        )
    _write_csv(
        output_path / "learning_curve_aggregate.csv",
        aggregate_rows,
        ["frame", "n_seeds", "mean", "sample_std"],
    )

    _plot_learning_curve(
        records,
        curve_frames,
        curve_means,
        curve_counts,
        output_path / "learning_curve.png",
        capacity,
    )
    if budget_comparison is not None:
        _write_csv(
            output_path / "training_budget_comparison.csv",
            _budget_csv_rows(budget_comparison),
            [
                "seed",
                "run_dir",
                "capacity",
                "status",
                "duplicate_seed",
                "device",
                "device_name",
                "first_frame",
                "first_games",
                "first_mean",
                "first_population_std",
                "second_frame",
                "second_games",
                "second_mean",
                "second_population_std",
                "paired_difference",
                "missing_points",
                "notes",
            ],
        )
    if budget_records:
        frames, means, counts = _aggregate_curve(budget_records)
        _plot_learning_curve(
            budget_records, frames, means, counts,
            output_path / "training_budget_learning_curve.png", capacity,
            title="Pong training-budget comparison",
        )
    (output_path / "summary.md").write_text(
        _markdown(summary), encoding="utf-8"
    )
    return summary


def _parse_seeds(value: str) -> tuple[int, ...]:
    try:
        seeds = tuple(sorted({int(item.strip()) for item in value.split(",") if item.strip()}))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate completed Pong runs into the Issue #28 report"
    )
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY)
    parser.add_argument("--seeds", type=_parse_seeds, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--budget-run",
        action="append",
        default=[],
        metavar="RUN",
        help=(
            "explicit run directory (or name under --runs-dir) for the opt-in "
            "Issue #41 training-budget comparison; repeat for each run"
        ),
    )
    parser.add_argument(
        "--budget-points",
        type=_parse_budget_points,
        default=DEFAULT_BUDGET_POINTS,
        metavar="FRAMES",
        help="two nominal frame points, e.g. 10M,20M (default: 10M,20M)",
    )
    parser.add_argument(
        "--failure-search-root",
        type=Path,
        metavar="ROOT",
        help=(
            "verify the archived Pong search evidence under ROOT (e.g. "
            "docs/evidence/pong-imitation) for the opt-in failure-search section"
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero on missing seeds, unfinished runs or config mismatches",
    )
    args = parser.parse_args(argv)
    summary = build_summary(
        args.runs_dir,
        args.output_dir,
        capacity=args.capacity,
        seeds=args.seeds,
        budget_runs=args.budget_run,
        budget_points=args.budget_points,
        failure_search_root=args.failure_search_root,
    )
    for warning in summary["warnings"]:
        print(f"WARNING: {warning}", flush=True)
    print(
        json.dumps(
            {
                "output_dir": str(Path(args.output_dir)),
                "seeds_present": summary["seeds_present"],
                "paper_vs_ours": summary["paper_vs_ours"],
                "warnings": len(summary["warnings"]),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 1 if args.strict and summary["warnings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
