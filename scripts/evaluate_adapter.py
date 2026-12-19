"""Re-score a saved adapter from the pinned base model, with or without the archive."""

import argparse
import json
import math
from pathlib import Path
import mlx.core as mx
from adapter import digest, evaluate, load
from backbone import features, head, snapshot
from protocol import ANCHORS, KINDS, SCALES, assignments, require
from replay import margins, changes


def rescore(scale, seed, kind, folder, offline):
    mx.set_cache_limit(128 * 1024**2)
    split = next(s for s in assignments() if s["seed"] == seed)
    path = snapshot(scale, offline)
    data, tokens, _ = features(path)
    matrix = head(path)
    adapter = load(folder / scale / f"{seed}-{kind}.npz", matrix.shape[1], kind)
    baseline = evaluate(data, matrix)
    adapted = evaluate(data, matrix, adapter)
    record = folder / f"{scale}.json"
    if record.exists():
        doc = json.loads(record.read_text())
        (run,) = (r for r in doc["runs"] if r["seed"] == seed and r["kind"] == kind)
        require(
            run["weights"] == digest(adapter) and tokens == doc["tokens"],
            "model mismatch",
        )
        for original, current in [(doc["native"], baseline), (run["logp"], adapted)]:
            require(
                original.keys() == current.keys()
                and all(
                    len(original[k]) == len(row)
                    and all(
                        math.isclose(x, y, rel_tol=0, abs_tol=1e-5)
                        for x, y in zip(original[k], row)
                    )
                    for k, row in current.items()
                ),
                "logp mismatch",
            )
        print("Stored tensors and token scores verified.")
    base, after = margins(tokens, baseline), margins(tokens, adapted)
    for name, ids in (
        ("train", split["train"]),
        ("test", split["test"]),
        ("anchors", ANCHORS),
    ):
        print(name, changes(ids, base, after))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=SCALES, required=True)
    parser.add_argument(
        "--seed", type=int, choices=[s["seed"] for s in assignments()], required=True
    )
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    rescore(args.scale, args.seed, args.kind, args.out, args.offline)
