"""Native 8B sensitivity using the recovered 500-update, 5+3 sampling schedule."""

import argparse
import math
from pathlib import Path
import time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from adapter import Residual, digest, save, load, evaluate, per_token, scores
from backbone import features, head, snapshot
from protocol import (
    ANCHORS,
    KINDS,
    MODELS,
    assignments,
    inputs,
    long_batches,
    require,
    write,
)


def pack(data, keys):
    entries = [data[k] for k in keys]
    return (
        mx.concatenate([x[0] for x in entries]),
        mx.concatenate([x[1] for x in entries]),
        [x[2] for x in entries],
    )


def objective(model, matrix, packed):
    h, targets, groups = packed
    lp = per_token(model(h), targets, matrix)
    start = 0
    total = mx.array(0.0)
    require(len(groups) == 8, "expected five training examples and three anchors")
    for i, lengths in enumerate(groups):
        n = sum(lengths)
        s = scores(lp[start : start + n], lengths)
        start += n
        m = s[0] - mx.max(s[1:])
        floor, weight = (1.5, 1.0) if i < 5 else (0.1, 2.0)
        total = total + weight * mx.maximum(0.0, floor - m)
    require(start == lp.size, "extra tokens")
    return total / 8


def fit(data, matrix, split, kind):
    mx.random.seed(split["seed"])
    model = Residual(matrix.shape[1], kind)
    opt = optim.AdamW(learning_rate=5e-4, weight_decay=0.01)
    step = nn.value_and_grad(model, objective)
    trace = []
    for train_ids, controls in long_batches(split, kind):
        value, g = step(model, matrix, pack(data, train_ids + controls))
        g, norm = optim.clip_grad_norm(g, 1.0)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state, value, norm)
        trace.append([float(value), float(norm)])
    require(
        all(math.isfinite(v) for t in trace for v in t)
        and max(t[1] for t in trace) > 0,
        "no finite gradient",
    )
    return model, trace


def run(destination, offline):
    start = time.monotonic()
    target = destination / "long8B"
    target.mkdir(exist_ok=False, parents=True)
    mx.set_cache_limit(128 * 1024**2)
    path = snapshot("8B", offline)
    data, tokens, _ = features(path)
    matrix = head(path)
    doc = dict(
        model=MODELS["8B"]["revision"],
        inputs=inputs(),
        scale="8B",
        anchors=ANCHORS,
        width=matrix.shape[1],
        tokens=tokens,
        native=evaluate(data, matrix),
        runs=[],
    )
    for split in assignments():
        if split["design"] != "item":
            continue
        train_data = {k: data[k] for k in split["train"] + ANCHORS}
        require(set(split["test"]).isdisjoint(train_data), "leakage")
        for kind in KINDS:
            model, trace = fit(train_data, matrix, split, kind)
            path = target / f"{split['seed']}-{kind}.npz"
            save(model, path)
            restored = load(path, matrix.shape[1], kind)
            require(digest(model) == digest(restored), "tensor round trip")
            logp = evaluate(data, matrix, restored)
            keys = [split["train"][0], split["test"][0], ANCHORS[0]]
            require(
                evaluate({k: data[k] for k in keys}, matrix, model)
                == {k: logp[k] for k in keys},
                "prediction round trip",
            )
            doc["runs"].append(
                dict(
                    **split, kind=kind, trace=trace, weights=digest(restored), logp=logp
                )
            )
            print(
                split["seed"],
                kind,
                round(time.monotonic() - start, 1),
                "s, peak GB",
                round(mx.get_peak_memory() / 1e9, 2),
                flush=True,
            )
    write(destination / "long8B.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    run(a.out, a.offline)
