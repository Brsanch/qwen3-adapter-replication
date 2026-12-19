"""Stream the unmodified Qwen3 blocks over one right-padded, teacher-forced batch."""

import json
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3 import ModelArgs, TransformerBlock, create_attention_mask
from tokenizers import Tokenizer
from protocol import MODELS, require, sha, encode


def snapshot(scale, offline):
    from huggingface_hub import snapshot_download

    spec = MODELS[scale]
    p = Path(
        snapshot_download(
            spec["repo"],
            revision=spec["revision"],
            allow_patterns=list(spec["files"]),
            local_files_only=offline,
            max_workers=1,
        )
    )
    for name, expected in spec["files"].items():
        require(sha(p / name) == expected, f"checkpoint digest {name}")
    return p


class Weights:
    """Only materialize requested tensors. Never evaluate a whole shard."""

    def __init__(self, path):
        self.path = path
        self.index = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.args = ModelArgs.from_dict(json.loads((path / "config.json").read_text()))
        self.shard = None

    def get(self, name):
        shard = self.index[name]
        if shard != self.shard:
            self.tensors = mx.load(str(self.path / shard))
            self.shard = shard
        # Pop evaluated arrays to release the layer after its forward pass.
        return self.tensors.pop(name)

    def layer(self, i):
        prefix = f"model.layers.{i}."
        block = TransformerBlock(self.args)
        block.load_weights(
            [
                (key[len(prefix) :], self.get(key))
                for key in self.index
                if key.startswith(prefix)
            ],
            strict=True,
        )
        block.eval()
        return block


def hidden(weights, x):
    h = weights.get("model.embed_tokens.weight")[x]
    mx.eval(h)
    mask = create_attention_mask(h, None)
    for i in range(weights.args.num_hidden_layers):
        h = weights.layer(i)(h, mask=mask, cache=None)
        mx.eval(h)
    norm = nn.RMSNorm(weights.args.hidden_size, eps=weights.args.rms_norm_eps)
    norm.weight = weights.get("model.norm.weight")
    h = norm(h)
    mx.eval(h)
    return h, norm


def features(path):
    tok = encode(Tokenizer.from_file(str(path / "tokenizer.json")))
    seqs = [r["prompt"] + option for r in tok.values() for option in r["options"]]
    width = max(map(len, seqs)) - 1
    x = mx.array([s[:-1] + [0] * (width + 1 - len(s)) for s in seqs])
    w = Weights(path)
    h, norm = hidden(w, x)
    data = {}
    i = 0
    for key, row in tok.items():
        start = len(row["prompt"]) - 1
        states = []
        targets = []
        lengths = []
        for option in row["options"]:
            states.append(h[i, start : start + len(option)])
            targets.extend(option)
            lengths.append(len(option))
            i += 1
        data[key] = (mx.concatenate(states), mx.array(targets), lengths)
    mx.eval([entry[0] for entry in data.values()])
    return data, tok, norm


def head(path, embedding=False):
    w = Weights(path)
    name = (
        "model.embed_tokens" if embedding or w.args.tie_word_embeddings else "lm_head"
    )
    matrix = w.get(name + ".weight")
    mx.eval(matrix)
    return matrix
