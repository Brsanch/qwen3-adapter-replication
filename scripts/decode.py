"""Greedy decoding control on Base checkpoints. No judging of free-form text."""

import argparse
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

from adapter import load
from backbone import snapshot
from protocol import KINDS, SCALES, assignments, require


def greedy(model, adapter, prompt, steps, all_positions, cached):
    cache = make_prompt_cache(model) if cached else None
    seq = list(prompt)
    require(seq and steps > 0, "empty prefix or continuation")
    generated = []
    for _ in range(steps):
        x = mx.array([seq[-1:] if cached and generated else seq])
        hidden = model.model(x, cache=cache)
        if all_positions:
            out = adapter(hidden)[:, -1:]
        else:
            out = adapter(hidden[:, -1:])
        if model.args.tie_word_embeddings:
            logits = model.model.embed_tokens.as_linear(out)
        else:
            logits = model.lm_head(out)
        token = int(mx.argmax(logits[0, -1]))
        generated.append(token)
        seq.append(token)
    return generated


def compare(model, adapter, prompt, steps):
    records = {}
    for cached in (False, True):
        rows = [
            greedy(model, adapter, prompt, steps, mode, cached)
            for mode in (True, False)
        ]
        require(rows[0] == rows[1], f"decoding modes disagree (cache={cached}): {rows}")
        records["cached" if cached else "full"] = rows[0]
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scale", choices=SCALES, required=True)
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument(
        "--seed", type=int, choices=[s["seed"] for s in assignments()], required=True
    )
    p.add_argument("--prompt", required=True)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    path = snapshot(a.scale, a.offline)
    model, _ = load_model(path)
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    adapter = load(
        a.out / a.scale / f"{a.seed}-{a.kind}.npz", model.args.hidden_size, a.kind
    )
    print(
        compare(
            model, adapter, tok.encode(a.prompt, add_special_tokens=False).ids, a.steps
        )
    )
