"""Read-only seed 1 archive audit. Author: 陈博文 (2260031814).

Run from any directory. JSON is printed to stdout; no run files are rewritten.
--checkpoint adds a local hash/tensor check; --tensorboard checks event scalars.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess


ROOT = Path(__file__).resolve().parents[3]
LAUNCH = "d3b95ba4ec181c76b9cb3632e7da05fc6f3750ed"
ARCHIVE = "0d7c00115466dd4b6c64aebdbb0202b78efbd0a4"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tensorboard", action="store_true")
    args = parser.parse_args()
    run = ROOT / "runs/seed1_cap200k_complete"
    read = lambda name: json.loads((run / name).read_text(encoding="utf-8"))
    cfg, result, ev, old = [read(n) for n in
                           ("config.json", "result.json", "evaluations.json", "verification.json")]
    require(result["status"] == "complete", "run incomplete")
    require(not (run / "failure.json").exists(), "failure marker in completed run")
    require(cfg["run"]["seed"] == 1 and cfg["algo"]["replay_capacity"] == 200000, "wrong run")
    require(result["train"]["agent_steps"] == cfg["algo"]["total_agent_steps"] == 2500000, "steps")
    require(result["train"]["frames"] == 10000000, "frames")
    require(result["train"]["updates"] == len(range(12500, 2500000, 4)) == 621875, "updates")
    require(result["evaluations"] == ev and result["evaluation"] == ev[-1], "evaluation copies")
    require([e["at_frame"] for e in ev] == list(range(1000000, 10000001, 1000000)), "schedule")
    for e in ev:
        require(len(e["scores"]) == 30 and all(math.isfinite(v) for v in e["scores"]), "scores")
        for key, actual in (("mean", statistics.mean(e["scores"])),
                            ("std", statistics.pstdev(e["scores"])),
                            ("normalized", 100 * (statistics.mean(e["scores"]) + 20.7) / 30)):
            require(math.isclose(e[key], actual, rel_tol=0, abs_tol=1e-10), key)
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    require(len(metrics) == 11882 and all(math.isfinite(r["value"]) for r in metrics), "metrics")
    for tag in ("SPS", "epsilon", "q_values"):
        require([r["step"] for r in metrics if r["tag"] == tag] == list(range(1000, 2500001, 1000)), tag)
    returns = [r["value"] for r in metrics if r["tag"] == "episodic_return"]
    require(len(returns) == result["train"]["episodes"] == 1874, "episodes")
    require(math.isclose(statistics.mean(returns[-100:]), result["train"]["final_return_mean"]), "training mean")
    manifest = []
    for path in sorted(run.iterdir()):
        if path.is_file() and path.name != "agent.pt":
            relative = path.relative_to(ROOT).as_posix()
            archived = git("show", f"{ARCHIVE}:{relative}")
            current_blob = git("hash-object", "--path=" + relative, relative).decode().strip()
            archive_blob = git("rev-parse", f"{ARCHIVE}:{relative}").decode().strip()
            require(current_blob == archive_blob, "archive changed: " + relative)
            manifest.append({"path": relative, "local_bytes": path.stat().st_size,
                             "local_sha256": sha(path), "git_blob": archive_blob,
                             "archive_content_sha256": hashlib.sha256(archived).hexdigest()})
    output = {"author": "陈博文", "student_id": "2260031814",
              "checked_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
              "source_commit_at_launch": LAUNCH, "archive_commit": ARCHIVE,
              "checks_passed": True, "metric_records": len(metrics),
              "config": cfg, "historical_environment": read("environment.json"),
              "train": result["train"], "evaluations": ev, "files": manifest,
              "first_logged_q_value": next(r for r in metrics if r["tag"] == "q_values"),
              "checkpoint": {"historical_sha256": old["checkpoint_sha256"], "checked_locally": False}}
    if args.checkpoint:
        import torch
        actual = sha(args.checkpoint)
        require(actual == old["checkpoint_sha256"], "checkpoint hash differs from 2026-11-16 record")
        # Load only the already hash-verified, locally produced archive.
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        require(set(checkpoint) == {"policy", "target", "optimizer", "rng"}, "checkpoint keys")
        for key in ("policy", "target"):
            require(all(torch.isfinite(t).all().item() for t in checkpoint[key].values()), key)
        output["checkpoint"].update(checked_locally=True, sha256=actual,
                                     bytes=args.checkpoint.stat().st_size,
                                     keys=sorted(checkpoint), network_tensors_finite=True)
    if args.tensorboard:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        events = EventAccumulator(str(run), size_guidance={"scalars": 0}).Reload()
        for tag in {r["tag"] for r in metrics}:
            rows = [r for r in metrics if r["tag"] == tag]
            scalars = events.Scalars(tag)
            require(len(scalars) == len(rows), "event length: " + tag)
            require(all(s.step == r["step"] and math.isclose(s.value, r["value"], rel_tol=1e-6, abs_tol=1e-7)
                        for s, r in zip(scalars, rows)), "event values: " + tag)
        output["tensorboard"] = {"json_scalar_agreement": True,
                                  "max_sampled_rss_bytes": max(r.value for r in events.Scalars("rss_bytes"))}
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
