"""Combine teacher trajectories and filter exact training stacks from validation."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file


FIELDS = ("observations", "actions", "phases", "opening_seeds")


def load_collection(path):
    metadata = json.loads(path.with_suffix(".json").read_text())
    digest = sha256_file(path)
    if digest != metadata["npz_sha256"]:
        raise ValueError(f"collection digest differs for {path}")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {field: archive[field] for field in FIELDS}
        stack_hashes = archive["observation_hashes"]
    count = metadata["decisions_collected"]
    if any(len(data) != count for data in arrays.values()) or stack_hashes.shape != (count, 32):
        raise ValueError(f"collection row counts differ for {path}")
    if stack_hashes.dtype != np.uint8:
        raise ValueError(f"invalid stack digests for {path}")
    families = sorted(set(arrays["opening_seeds"].tolist()))
    return arrays, stack_hashes, {
        "path": str(path), "sha256": digest, "rows": count, "families": families,
    }


def save_npz(path, arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def assemble(training, validation, out):
    sources = []
    traj = {field: [] for field in FIELDS}
    families = set()
    seen = set()
    for path in training:
        arrays, hashes, info = load_collection(path)
        if families.intersection(info["families"]):
            raise ValueError(f"training collections share opening families with {path}")
        families.update(info["families"])
        seen.update(row.tobytes() for row in hashes)
        sources.append(info)
        for field in FIELDS:
            traj[field].append(arrays[field])
    arrays, hashes, held = load_collection(validation)
    if families.intersection(held["families"]):
        raise ValueError("training and validation share opening families")
    training_unique_stacks = len(seen)
    retain = []
    for index, row in enumerate(hashes):
        digest = row.tobytes()
        if digest not in seen:
            retain.append(index)
            seen.add(digest)
    if not retain:
        raise ValueError("no validation stacks remain after excluding training stacks")
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "expanded-train.npz"
    val_path = out / "expanded-validation.npz"
    save_npz(train_path, {field: np.concatenate(chunks) for field, chunks in traj.items()})
    save_npz(val_path, {field: values[retain] for field, values in arrays.items()})
    report = {
        "training_sources": sources, "training_sha256": sha256_file(train_path),
        "training_unique_stacks": training_unique_stacks, "validation_sha256": sha256_file(val_path),
        "validation_rows": len(retain),
    }
    atomic_write_json(out / "expanded-data.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, action="append", required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = assemble(args.train, args.validation, args.out)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
