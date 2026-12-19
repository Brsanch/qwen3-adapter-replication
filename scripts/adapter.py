"""Matched residual modules, native-head scoring and flat numeric checkpoints."""

import hashlib
import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from protocol import KINDS, batches, require


class Residual(nn.Module):
    """The recovered sigmoid product is a GLU. SwiGLU would require SiLU."""

    def __init__(self, width, kind):
        super().__init__()
        require(kind in KINDS, "unknown architecture")
        inner = 64 if kind == "glu" else 96
        self.up = nn.Linear(width, inner, bias=False)
        if kind == "glu":
            self.gate = nn.Linear(width, inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)

    def __call__(self, h):
        x = h.astype(mx.float32)
        u = self.up(x)
        if hasattr(self, "gate"):
            u = u * mx.sigmoid(self.gate(x))
        return (x + self.down(u)).astype(h.dtype)


def arrays(model):
    return {k: np.asarray(v) for k, v in sorted(tree_flatten(model.parameters()))}


def digest(model):
    h = hashlib.sha256()
    for k, a in arrays(model).items():
        h.update(f"{k}:{a.shape}:{a.dtype}:".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save(model, path):
    tensors = arrays(model)
    require(
        all(x.dtype == np.float32 and np.isfinite(x).all() for x in tensors.values()),
        "invalid checkpoint",
    )
    np.savez(path, **tensors)


def load(path, width, kind):
    model = Residual(width, kind)
    ref = dict(tree_flatten(model.parameters()))
    with np.load(path, allow_pickle=False) as archive:
        require(sorted(archive.files) == sorted(ref), "checkpoint keys")
        weights = []
        for key in ref:
            value = archive[key]
            require(
                value.shape == ref[key].shape
                and value.dtype == np.float32
                and np.isfinite(value).all(),
                f"invalid {key}",
            )
            weights.append((key, mx.array(value)))
    model.load_weights(weights, strict=True)
    return model


def per_token(h, target, matrix):
    """Full softmax over the native output vocabulary, FP32 log probabilities."""
    logits = (h @ matrix.T).astype(mx.float32)
    return -nn.losses.cross_entropy(logits, target, reduction="none")


def scores(lp, lengths):
    sums, start = [], 0
    for length in lengths:
        sums.append(mx.sum(lp[start : start + length]))
        start += length
    require(start == lp.size, "token count mismatch")
    return mx.stack(sums)


def margin(model, matrix, example):
    h, targets, lengths = example
    s = scores(per_token(model(h), targets, matrix), lengths)
    return s[0] - mx.max(s[1:])


def loss(model, matrix, item, control):
    a = mx.maximum(0.0, 1.5 - margin(model, matrix, item))
    b = mx.maximum(0.0, 0.1 - margin(model, matrix, control))
    return (a + 2 * b) / 2


def evaluate(data, matrix, transform=None):
    rows = {}
    for key, (h, targets, _) in data.items():
        z = h if transform is None else transform(h)
        rows[key] = per_token(z, targets, matrix).tolist()
    return rows


def train(data, matrix, split, kind):
    mx.random.seed(split["seed"])
    model = Residual(matrix.shape[1], kind)
    opt = optim.AdamW(learning_rate=5e-4, weight_decay=0.01)
    step = nn.value_and_grad(model, loss)
    trace = []
    for i, j in batches(split):
        value, grad = step(model, matrix, data[i], data[j])
        grad, norm = optim.clip_grad_norm(grad, 1.0)
        opt.update(model, grad)
        mx.eval(model.parameters(), opt.state, value, norm)
        trace.append([float(value), float(norm)])
    require(
        all(math.isfinite(v) for row in trace for v in row)
        and max(g for _, g in trace) > 0,
        "non-finite training trace or no gradient",
    )
    return model, trace
