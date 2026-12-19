"""Train the entire paired panel. Existing outputs are never used for fitting."""

import argparse
import time
from pathlib import Path
import mlx.core as mx
from adapter import digest, evaluate, load, save, train
from backbone import features, head, snapshot
from protocol import (
    ANCHORS,
    IDS,
    KINDS,
    MODELS,
    SCALES,
    assignments,
    inputs,
    require,
    write,
)


def run(scale, destination, offline):
    start = time.monotonic()
    mx.set_cache_limit(128 * 1024**2)
    target = destination / scale
    target.mkdir(exist_ok=False, parents=True)
    print("Checking checkpoint", scale, flush=True)
    path = snapshot(scale, offline)
    data, tokens, norm = features(path)
    print("States", scale, round(time.monotonic() - start), "seconds", flush=True)
    doc = dict(
        scale=scale,
        model=MODELS[scale]["revision"],
        inputs=inputs(),
        tokens=tokens,
        anchors=ANCHORS,
        runs=[],
    )
    if scale == "8B":
        proxy = head(path, embedding=True)
        doc["embedding"] = evaluate(data, proxy)
        doc["embedding_twice"] = evaluate(data, proxy, norm)
        del proxy
    matrix = head(path)
    doc["width"] = matrix.shape[1]
    doc["native"] = evaluate(data, matrix)
    if scale == "8B":
        doc["native_twice"] = evaluate(data, matrix, norm)
    for split in assignments():
        train_data = {k: data[k] for k in split["train"] + ANCHORS}
        require(
            set(split["test"]).isdisjoint(train_data)
            and set(split["train"] + split["test"]) == set(IDS),
            "data leakage",
        )
        for kind in KINDS:
            model, trace = train(train_data, matrix, split, kind)
            checkpoint = target / f"{split['seed']}-{kind}.npz"
            save(model, checkpoint)
            restored = load(checkpoint, matrix.shape[1], kind)
            require(digest(model) == digest(restored), "tensor round trip")
            sample = {
                key: data[key]
                for key in [split["train"][0], split["test"][0], ANCHORS[0]]
            }
            before = evaluate(sample, matrix, model)
            after = evaluate(data, matrix, restored)
            require(
                before == {key: after[key] for key in before}, "prediction round trip"
            )
            doc["runs"].append(
                dict(
                    **split,
                    kind=kind,
                    trace=trace,
                    weights=digest(restored),
                    logp=after,
                )
            )
            print(
                scale,
                split["seed"],
                kind,
                round(time.monotonic() - start, 1),
                "s, peak GB",
                round(mx.get_peak_memory() / 1e9, 2),
                flush=True,
            )
    write(destination / f"{scale}.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--scale", choices=SCALES, required=True)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    run(a.scale, a.out, a.offline)
