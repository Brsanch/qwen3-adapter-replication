"""Isolate the nonzero starting map on the recovered five 8B splits."""

import argparse
from pathlib import Path
import mlx.core as mx
from adapter import Residual, evaluate, digest
from backbone import features, head, snapshot
from protocol import KINDS, MODELS, assignments, inputs, write


def run(destination, offline):
    mx.set_cache_limit(128 * 1024**2)
    path = snapshot("8B", offline)
    data, tokens, _ = features(path)
    matrix = head(path)
    doc = dict(
        model=MODELS["8B"]["revision"],
        inputs=inputs(),
        tokens=tokens,
        native=evaluate(data, matrix),
        runs=[],
    )
    for split in assignments():
        if split["design"] != "item":
            continue
        for kind in KINDS:
            mx.random.seed(split["seed"])
            model = Residual(matrix.shape[1], kind)
            doc["runs"].append(
                dict(
                    **split,
                    kind=kind,
                    weights=digest(model),
                    logp=evaluate(data, matrix, model),
                )
            )
    write(destination / "initial8B.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    run(args.out, args.offline)
