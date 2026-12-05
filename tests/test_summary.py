"""Issue #28: traceable aggregation of completed run logs."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from miae01_dqn.summary import DEFAULT_CAPACITY, _verdict, build_summary, main


def _write_run(
    runs_dir: Path,
    root: Path,
    seed: int,
    mean: float,
    *,
    capacity: int = DEFAULT_CAPACITY,
    steps: int = 2_500_000,
    games: int = 30,
    lr: float = 2.5e-4,
    name_suffix: str = "",
) -> Path:
    run_dir = runs_dir / f"seed{seed}_cap{capacity}_complete{name_suffix}"
    run_dir.mkdir(parents=True)
    config = {
        "env": {"env_id": "ALE/Pong-v5", "action_repeat": 4},
        "optim": {"lr": lr, "kind": "rmsprop"},
        "algo": {
            "replay_capacity": capacity,
            "total_agent_steps": steps,
            "action_repeat": 4,
            "gamma": 0.99,
        },
        "eval": {"episodes": games, "every_frames": 1_000_000},
        "run": {"seed": seed, "run_name": run_dir.name, "device": "cuda"},
    }
    final_scores = [mean - 1.0] * (games // 2) + [mean + 1.0] * (games - games // 2)
    middle_scores = [-20.0] * games
    evaluations = [
        {"at_frame": steps * 2, "scores": middle_scores, "mean": -20.0, "std": 0.0},
        {"at_frame": steps * 4, "scores": final_scores, "mean": mean, "std": 1.0},
    ]
    result = {
        "status": "complete",
        "train": {
            "agent_steps": steps,
            "frames": steps * 4,
            "updates": steps // 4,
            "episodes": 10,
            "wall_clock_s": 12.5,
            "final_return_mean": mean,
        },
        "evaluation": evaluations[-1],
        "wall_clock_s": 13.5,
        "rss_bytes": 5 * 2**30,
        "run_dir": str(run_dir),
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    (run_dir / "evaluations.json").write_text(json.dumps(evaluations), encoding="utf-8")
    return run_dir


def _budget_scores(mean: float, games: int = 30) -> list[float]:
    low = mean - 1.0
    high = mean + 1.0
    return [low] * (games // 2) + [high] * (games - games // 2)


def _write_budget_run(
    runs_dir: Path,
    seed: int,
    earlier_mean: float,
    later_mean: float,
    *,
    earlier_frame: int = 10_000_000,
    later_frame: int = 20_000_000,
    capacity: int = DEFAULT_CAPACITY,
    earlier_games: int = 30,
    later_games: int = 30,
    device_name: str = "Test GPU",
    status: str = "complete",
    name_suffix: str = "",
) -> Path:
    """A complete run whose evaluations include both nominal-frame points."""
    steps = later_frame // 4
    run_dir = runs_dir / f"seed{seed}_cap{capacity}_budget{name_suffix}"
    run_dir.mkdir(parents=True)
    config = {
        "env": {"env_id": "ALE/Pong-v5", "action_repeat": 4},
        "optim": {"lr": 2.5e-4, "kind": "rmsprop"},
        "algo": {
            "replay_capacity": capacity,
            "total_agent_steps": steps,
            "action_repeat": 4,
            "gamma": 0.99,
        },
        "eval": {"episodes": 30, "every_frames": 1_000_000},
        "run": {"seed": seed, "run_name": run_dir.name, "device": "cuda"},
    }
    earlier_scores = _budget_scores(earlier_mean, earlier_games)
    later_scores = _budget_scores(later_mean, later_games)
    evaluations = [
        {
            "at_frame": earlier_frame,
            "scores": earlier_scores,
            "mean": float(sum(earlier_scores) / len(earlier_scores)),
            "std": float(
                (sum((score - earlier_mean) ** 2 for score in earlier_scores) / len(earlier_scores))
                ** 0.5
            ),
        },
        {
            "at_frame": later_frame,
            "scores": later_scores,
            "mean": float(sum(later_scores) / len(later_scores)),
            "std": float(
                (sum((score - later_mean) ** 2 for score in later_scores) / len(later_scores))
                ** 0.5
            ),
        },
    ]
    result = {
        "status": status,
        "train": {
            "agent_steps": steps,
            "frames": later_frame,
            "updates": steps // 4,
            "episodes": 10,
            "wall_clock_s": 60.0,
            "final_return_mean": later_mean,
        },
        "evaluation": evaluations[-1],
        "wall_clock_s": 61.0,
        "rss_bytes": 4 * 2**30,
        "run_dir": str(run_dir),
    }
    environment = {
        "torch": "2.4.1+cu121",
        "device": "cuda",
        "device_name": device_name,
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    (run_dir / "evaluations.json").write_text(json.dumps(evaluations), encoding="utf-8")
    (run_dir / "environment.json").write_text(json.dumps(environment), encoding="utf-8")
    return run_dir


def test_summary_writes_tables_and_uses_seed_sample_std(tmp_path):
    runs_dir = tmp_path / "runs"
    for seed, mean in [(1, 2.0), (2, 4.0), (3, 6.0)]:
        _write_run(runs_dir, tmp_path, seed, mean)
    output = tmp_path / "report"

    summary = build_summary(runs_dir, output)

    assert summary["seeds_present"] == [1, 2, 3]
    assert summary["paper_vs_ours"]["mean"] == pytest.approx(4.0)
    assert summary["paper_vs_ours"]["sample_std"] == pytest.approx(2.0)
    assert summary["paper_vs_ours"]["normalized"] == pytest.approx(
        100.0 * (4.0 - (-20.7)) / (9.3 - (-20.7))
    )
    assert not any("缺少种子" in warning for warning in summary["warnings"])
    for name in (
        "summary.json",
        "summary.md",
        "per_seed.csv",
        "learning_curve_per_seed.csv",
        "learning_curve_aggregate.csv",
        "learning_curve.png",
    ):
        assert (output / name).is_file(), name
    assert (output / "learning_curve.png").stat().st_size > 0

    with (output / "per_seed.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [float(row["final_mean"]) for row in rows] == [2.0, 4.0, 6.0]
    assert (output / "summary.md").read_text(encoding="utf-8").count("| 2.000") >= 1


def test_verdict_uses_preregistered_thresholds():
    assert _verdict(9.4).startswith("supported:")
    assert _verdict(0.1).startswith("partially supported:")
    assert _verdict(-0.1).startswith("not supported:")
    assert _verdict(-21.0).startswith("not supported:")


def test_missing_seed_and_unfinished_run_are_explicit(tmp_path):
    runs_dir = tmp_path / "runs"
    _write_run(runs_dir, tmp_path, 1, 2.0)
    partial = runs_dir / "seed2_cap200000_incomplete"
    partial.mkdir()
    config = json.loads((runs_dir / "seed1_cap200000_complete" / "config.json").read_text())
    config["run"]["seed"] = 2
    config["run"]["run_name"] = partial.name
    (partial / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (partial / "progress.json").write_text(json.dumps({"agent_steps": 120_000}), encoding="utf-8")

    summary = build_summary(runs_dir, tmp_path / "report")

    warnings = "\n".join(summary["warnings"])
    assert "seed 2" in warnings and "120000" in warnings
    assert "缺少种子 3" in warnings
    assert "1/3" in warnings
    assert summary["seeds_present"] == [1]


def test_unfinished_training_budget_is_rejected(tmp_path):
    runs_dir = tmp_path / "runs"
    run_dir = _write_run(runs_dir, tmp_path, 1, 2.0)
    result = json.loads((run_dir / "result.json").read_text())
    result["train"]["agent_steps"] = 1000
    result["train"]["frames"] = 4000
    (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")

    summary = build_summary(runs_dir, tmp_path / "report")

    warnings = "\n".join(summary["warnings"])
    assert "训练未跑满" in warnings
    assert summary["records"] == []


def test_non_30_game_final_evaluation_is_rejected(tmp_path):
    runs_dir = tmp_path / "runs"
    _write_run(runs_dir, tmp_path, 1, 2.0, games=29)

    summary = build_summary(runs_dir, tmp_path / "report")

    warnings = "\n".join(summary["warnings"])
    assert "29 games" in warnings
    assert summary["records"] == []


def test_config_mismatch_is_reported(tmp_path):
    runs_dir = tmp_path / "runs"
    _write_run(runs_dir, tmp_path, 1, 2.0)
    _write_run(runs_dir, tmp_path, 2, 4.0, lr=1e-4)

    summary = build_summary(runs_dir, tmp_path / "report", seeds=(1, 2))

    warnings = "\n".join(summary["warnings"])
    assert "配置不一致" in warnings
    assert "optim.lr" in warnings


def test_capacity_ablation_is_paired_by_seed(tmp_path):
    runs_dir = tmp_path / "runs"
    _write_run(runs_dir, tmp_path, 1, 10.0)
    _write_run(runs_dir, tmp_path, 2, 12.0)
    _write_run(runs_dir, tmp_path, 1, 8.0, capacity=50_000)
    _write_run(runs_dir, tmp_path, 2, 9.0, capacity=50_000)
    _write_run(runs_dir, tmp_path, 1, 7.0, capacity=100_000)

    summary = build_summary(runs_dir, tmp_path / "report", seeds=(1, 2))

    rows = {row["capacity"]: row for row in summary["capacity_ablation"]}
    assert rows[50_000]["seeds"] == [1, 2]
    assert rows[50_000]["mean_paired_difference"] == pytest.approx(-2.5)
    assert rows[100_000]["seeds"] == [1]
    assert rows[100_000]["mean_paired_difference"] == pytest.approx(-3.0)
    assert rows[50_000]["mean_rss_bytes"] == pytest.approx(5 * 2**30)


def test_checkpoint_sha_and_strict_cli(tmp_path):
    runs_dir = tmp_path / "runs"
    run_dir = _write_run(runs_dir, tmp_path, 1, 2.0)
    _write_run(runs_dir, tmp_path, 2, 4.0)
    _write_run(runs_dir, tmp_path, 3, 6.0)
    (run_dir / "verification.json").write_text(
        json.dumps({"checkpoint_sha256": "a" * 64}), encoding="utf-8"
    )

    assert main(["--runs-dir", str(runs_dir), "--output-dir", str(tmp_path / "strict")]) == 0
    assert main(
        [
            "--runs-dir",
            str(runs_dir),
            "--output-dir",
            str(tmp_path / "strict"),
            "--seeds",
            "1,2",
            "--strict",
        ]
    ) == 1
    summary = build_summary(runs_dir, tmp_path / "report", seeds=(1, 2, 3))
    assert summary["records"][0]["checkpoint_sha256"] == "a" * 64


def test_default_summary_omits_the_training_budget_comparison(tmp_path):
    runs_dir = tmp_path / "runs"
    for seed, mean in [(1, 2.0), (2, 4.0), (3, 6.0)]:
        _write_run(runs_dir, tmp_path, seed, mean)
    output = tmp_path / "report"

    summary = build_summary(runs_dir, output)

    assert "training_budget_comparison" not in summary
    assert not (output / "training_budget_comparison.csv").exists()
    assert "训练预算对比" not in (output / "summary.md").read_text(encoding="utf-8")


def test_training_budget_comparison_pairs_points_within_each_run(tmp_path):
    runs_dir = tmp_path / "runs"
    run1 = _write_budget_run(runs_dir, 1, 2.0, 6.0, device_name="GPU A")
    run2 = _write_budget_run(runs_dir, 2, 0.0, 2.0, device_name="GPU B")
    output = tmp_path / "report"

    summary = build_summary(
        runs_dir,
        output,
        seeds=(),
        budget_runs=[run1, run2],
        budget_points=("10M", "20M"),
    )

    comparison = summary["training_budget_comparison"]
    assert comparison["requested_points"] == [10_000_000, 20_000_000]
    assert comparison["paired_seeds"] == [1, 2]
    assert comparison["n_pairs"] == 2
    assert comparison["per_seed_paired_differences"] == {"1": 4.0, "2": 2.0}
    assert comparison["mean_paired_difference"] == pytest.approx(3.0)
    assert comparison["sample_std_paired_difference"] == pytest.approx(math.sqrt(2.0))
    assert comparison["later_mean"] == pytest.approx(4.0)
    assert comparison["later_minus_human"] == pytest.approx(-5.3)
    assert comparison["later_minus_paper_dqn"] == pytest.approx(-14.9)
    assert (output / "training_budget_learning_curve.png").stat().st_size > 0
    assert {hardware["device_name"] for hardware in comparison["hardware"]} == {
        "GPU A",
        "GPU B",
    }
    for entry in comparison["runs"]:
        assert entry["status"] == "complete"
        assert entry["points"]["10000000"]["games"] == 30
        assert entry["points"]["20000000"]["games"] == 30
        assert len(entry["points"]["10000000"]["scores"]) == 30
        assert len(entry["points"]["20000000"]["scores"]) == 30
        assert not entry["missing_points"]

    with (output / "training_budget_comparison.csv").open(encoding="utf-8") as handle:
        rows = {int(row["seed"]): row for row in csv.DictReader(handle)}
    assert float(rows[1]["first_mean"]) == pytest.approx(2.0)
    assert float(rows[1]["second_mean"]) == pytest.approx(6.0)
    assert float(rows[1]["paired_difference"]) == pytest.approx(4.0)
    assert rows[1]["device_name"] == "GPU A"
    assert rows[1]["missing_points"] == ""

    markdown = (output / "summary.md").read_text(encoding="utf-8")
    assert "训练预算对比（10M vs 20M 名义帧）" in markdown
    assert "GPU A" in markdown and "GPU B" in markdown
    assert "4.000" in markdown and "2.000" in markdown


def test_training_budget_comparison_reports_single_seed_without_sample_std(tmp_path):
    runs_dir = tmp_path / "runs"
    run = _write_budget_run(runs_dir, 7, 1.0, 5.0, device_name="Solo GPU")
    output = tmp_path / "report"

    summary = build_summary(
        runs_dir, output, seeds=(), budget_runs=[run]
    )

    comparison = summary["training_budget_comparison"]
    assert comparison["n_pairs"] == 1
    assert comparison["mean_paired_difference"] == pytest.approx(4.0)
    assert comparison["sample_std_paired_difference"] is None
    warnings = "\n".join(summary["warnings"])
    assert "只有 1 个完整配对种子" in warnings
    markdown = (output / "summary.md").read_text(encoding="utf-8")
    assert "仅 1 个完整配对种子" in markdown


def test_training_budget_comparison_rejects_a_point_without_30_scores(tmp_path):
    runs_dir = tmp_path / "runs"
    run = _write_budget_run(runs_dir, 1, 2.0, 6.0, earlier_games=29)

    summary = build_summary(runs_dir, tmp_path / "report", seeds=(), budget_runs=[run])

    comparison = summary["training_budget_comparison"]
    entry = comparison["runs"][0]
    assert comparison["n_pairs"] == 0
    assert entry["status"] == "incomplete"
    assert entry["paired_difference"] is None
    assert entry["missing_points"] == [10_000_000]
    assert "29 局" in entry["point_errors"]["10000000"]
    assert "29 局" in "\n".join(summary["warnings"])


def test_training_budget_comparison_reports_missing_and_incomplete_runs(tmp_path):
    runs_dir = tmp_path / "runs"
    ten_million = _write_run(runs_dir, tmp_path, 1, 2.0)
    incomplete = _write_budget_run(runs_dir, 2, 1.0, 3.0, status="incomplete")

    summary = build_summary(
        runs_dir,
        tmp_path / "report",
        seeds=(),
        budget_runs=[ten_million, incomplete],
    )

    comparison = summary["training_budget_comparison"]
    assert comparison["n_pairs"] == 0
    entries = {entry["run_dir"]: entry for entry in comparison["runs"]}
    archived = entries[str(ten_million)]
    assert archived["status"] == "complete"
    assert archived["missing_points"] == [20_000_000]
    assert archived["paired_difference"] is None
    failed = entries[str(incomplete)]
    assert failed["status"] == "incomplete"
    assert failed["paired_difference"] is None
    warnings = "\n".join(summary["warnings"])
    assert "缺少 20M 名义帧评测" in warnings
    assert "训练未跑满" in warnings
    assert "无法产生配对差值" in warnings


def test_budget_comparison_cli_is_opt_in(tmp_path):
    runs_dir = tmp_path / "runs"
    run1 = _write_budget_run(runs_dir, 1, 2.0, 6.0)
    run2 = _write_budget_run(runs_dir, 2, 0.0, 2.0)
    output = tmp_path / "report"

    assert (
        main(
            [
                "--runs-dir",
                str(runs_dir),
                "--output-dir",
                str(output),
                "--seeds",
                "1,2",
                "--budget-run",
                str(run1),
                "--budget-run",
                str(run2),
                "--budget-points",
                "10M,20M",
            ]
        )
        == 0
    )
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["training_budget_comparison"]["n_pairs"] == 2
    assert (output / "training_budget_comparison.csv").is_file()


def test_duplicate_selected_seeds_are_excluded_from_aggregate(tmp_path):
    runs_dir = tmp_path / "runs"
    run_a = _write_budget_run(runs_dir, 1, 0.0, 2.0, name_suffix="_a")
    run_b = _write_budget_run(runs_dir, 1, 0.0, 6.0, name_suffix="_b")
    output = tmp_path / "report"

    summary = build_summary(
        runs_dir,
        output,
        seeds=(),
        budget_runs=[run_a, run_b],
    )

    comparison = summary["training_budget_comparison"]
    assert comparison["n_pairs"] == 0
    assert comparison["paired_seeds"] == []
    assert comparison["per_seed_paired_differences"] == {}
    assert comparison["duplicate_seeds"] == [1]
    assert all(entry["duplicate_seed"] for entry in comparison["runs"])
    assert all(entry["paired_difference"] is None for entry in comparison["runs"])
    warnings = "\n".join(summary["warnings"])
    assert "种子 1 被显式选择了 2 个运行" in warnings
    assert "已从聚合中排除" in warnings
    with (output / "training_budget_comparison.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert all(row["duplicate_seed"] == "True" for row in rows)
    assert all(row["paired_difference"] == "" for row in rows)
    assert "重复种子（已排除）" in (output / "summary.md").read_text(encoding="utf-8")


def test_real_20m_run_does_not_displace_the_archived_10m_main_table(tmp_path):
    runs_dir = tmp_path / "runs"
    archived = _write_run(runs_dir, tmp_path, 1, 2.0)
    budget = _write_budget_run(runs_dir, 1, 1.0, 5.0)
    output = tmp_path / "report"

    default_summary = build_summary(runs_dir, output, seeds=(1,))

    assert default_summary["records"][0]["frames"] == 10_000_000
    assert default_summary["records"][0]["run_dir"] == str(archived)
    assert "training_budget_comparison" not in default_summary

    opt_in = build_summary(
        runs_dir,
        output,
        seeds=(1,),
        budget_runs=[budget],
    )

    assert opt_in["records"][0]["frames"] == 10_000_000
    assert opt_in["records"][0]["run_dir"] == str(archived)
    comparison = opt_in["training_budget_comparison"]
    assert comparison["n_pairs"] == 1
    assert comparison["runs"][0]["run_dir"] == str(budget)


def test_requested_seeds_without_a_pair_are_reported(tmp_path):
    runs_dir = tmp_path / "runs"
    run = _write_budget_run(runs_dir, 1, 2.0, 6.0)

    summary = build_summary(
        runs_dir,
        tmp_path / "report",
        seeds=(1, 2, 3),
        budget_runs=[run],
    )

    comparison = summary["training_budget_comparison"]
    assert comparison["requested_seeds"] == [1, 2, 3]
    assert comparison["paired_seeds"] == [1]
    assert comparison["missing_paired_seeds"] == [2, 3]
    warnings = "\n".join(summary["warnings"])
    assert "请求种子 [2, 3] 没有完整配对结果" in warnings
    assert "请求但缺少完整配对结果的种子：2, 3" in (
        tmp_path / "report" / "summary.md"
    ).read_text(encoding="utf-8")


def test_invalid_recorded_mean_is_reported_not_raised(tmp_path):
    runs_dir = tmp_path / "runs"
    run = _write_budget_run(runs_dir, 1, 2.0, 6.0)
    evaluations = json.loads((run / "evaluations.json").read_text(encoding="utf-8"))
    evaluations[0]["mean"] = "not-a-number"
    (run / "evaluations.json").write_text(json.dumps(evaluations), encoding="utf-8")

    summary = build_summary(runs_dir, tmp_path / "report", seeds=(), budget_runs=[run])

    comparison = summary["training_budget_comparison"]
    assert comparison["n_pairs"] == 0
    entry = comparison["runs"][0]
    assert entry["status"] == "incomplete"
    assert entry["paired_difference"] is None
    assert "记录" in entry["error"] and "无效" in entry["error"]
    assert "记录的均值/标准差无效" in "\n".join(summary["warnings"])


def test_overflowing_score_std_is_reported_not_raised(tmp_path):
    runs_dir = tmp_path / "runs"
    run = _write_budget_run(runs_dir, 1, 2.0, 6.0)
    evaluations = json.loads((run / "evaluations.json").read_text(encoding="utf-8"))
    evaluations[0]["scores"] = [1e308, -1e308] * 15
    evaluations[0]["mean"] = 0.0
    evaluations[0]["std"] = 0.0
    (run / "evaluations.json").write_text(json.dumps(evaluations), encoding="utf-8")

    summary = build_summary(runs_dir, tmp_path / "report", seeds=(), budget_runs=[run])

    comparison = summary["training_budget_comparison"]
    assert comparison["n_pairs"] == 0
    entry = comparison["runs"][0]
    assert entry["status"] == "incomplete"
    assert entry["paired_difference"] is None
    assert entry["error"] is not None
    assert "非有限" in "\n".join(summary["warnings"])


def test_explicit_budget_run_is_excluded_from_main_table(tmp_path):
    runs_dir = tmp_path / "runs"
    archived = _write_run(runs_dir, tmp_path, 1, 2.0, name_suffix="_archived")
    selected = _write_run(runs_dir, tmp_path, 1, -5.0, name_suffix="_budget10")

    summary = build_summary(
        runs_dir,
        tmp_path / "report",
        seeds=(1,),
        budget_runs=[selected],
    )

    assert summary["records"][0]["run_dir"] == str(archived)
    assert summary["training_budget_comparison"]["runs"][0]["run_dir"] == str(selected)


def test_failure_search_integration_is_opt_in(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    runs_dir = tmp_path / "runs"
    _write_run(runs_dir, tmp_path, 1, 2.0)
    output = tmp_path / "report"

    default = build_summary(runs_dir, output, seeds=(1,))
    assert default["failure_search"]["available"] is False
    assert "未选择 --failure-search-root" in default["failure_search"]["reason"]

    summary = build_summary(
        runs_dir,
        output,
        seeds=(1,),
        failure_search_root=repo / "docs" / "evidence" / "pong-imitation",
    )
    search = summary["failure_search"]
    assert search["available"] is True and search["verified"] is True
    assert search["frame_window"] == 19172
    assert search["arms"]["uniform"]["unique_first_failures"] == 24
    assert search["arms"]["top_k"]["unique_first_failures"] == 37
    assert search["arms"]["uniform"]["frames"] == 18912
    assert search["replay"]["case_id"] == "formal-70304"
    assert (output / "pong-search-matched-budget.png").stat().st_size > 0
    assert (output / "pong-search-trials.csv").stat().st_size > 0
    with (output / "pong-search-trials.csv").open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert "executed_prefix_json" in reader.fieldnames
        assert "continuation_seed" in reader.fieldnames
        first = next(reader)
    assert isinstance(json.loads(first["executed_prefix_json"]), list)
    markdown = (output / "summary.md").read_text(encoding="utf-8")
    assert "均匀 | 61/64" in markdown and "代理排序 | 64/64" in markdown
