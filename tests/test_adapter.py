"""Small end-to-end controls using real MLX-LM layers and synthetic weights."""

import json
from pathlib import Path
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.qwen3 import Model, ModelArgs

from adapter import Residual, digest, load, loss, per_token, save, train, evaluate
from backbone import hidden, head, Weights
from decode import compare
from protocol import ANCHORS, IDS, KINDS, ITEMS, assignments, batches
from replay import changes, margins


class Study(unittest.TestCase):
    def setUp(self):
        mx.random.seed(93)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def test_assignments(self):
        topics = {f["id"]: f["topic"] for f in ITEMS}
        schedule = list(assignments())
        self.assertEqual(
            [s["seed"] for s in schedule], [*range(100, 105), *range(200, 205)]
        )
        for s in schedule:
            self.assertEqual((len(s["train"]), len(s["test"])), (15, 16))
            self.assertEqual(set(s["train"] + s["test"]), set(IDS))
            self.assertFalse(set(s["test"]) & set(ANCHORS))
            if s["design"] == "topic":
                self.assertFalse(
                    {topics[k] for k in s["train"]} & {topics[k] for k in s["test"]}
                )
            samples, controls = zip(*batches(s))
            self.assertEqual(set(samples), set(s["train"]))
            self.assertEqual(set(controls), set(ANCHORS))
            self.assertTrue(all(samples.count(i) == 3 for i in s["train"]))
        self.assertTrue(
            all(2 <= sum(i in s["test"] for s in schedule[5:]) <= 3 for i in IDS)
        )

    def test_shift_native_projection_and_generation(self):
        for tied in (True, False):
            config = dict(
                model_type="qwen3",
                hidden_size=64,
                num_hidden_layers=2,
                intermediate_size=128,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=32,
                rms_norm_eps=1e-6,
                vocab_size=150,
                max_position_embeddings=128,
                rope_theta=10000,
                tie_word_embeddings=tied,
            )
            model = Model(ModelArgs.from_dict(config))
            model.eval()
            tensors = dict(tree_flatten(model.parameters()))
            mx.save_safetensors(str(self.folder / "tiny.safetensors"), tensors)
            (self.folder / "config.json").write_text(json.dumps(config))
            (self.folder / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": dict.fromkeys(tensors, "tiny.safetensors")})
            )
            x = mx.array([[3, 4, 5, 6], [4, 6, 7, 0]])
            z, _ = hidden(Weights(self.folder), x)
            w = head(self.folder)
            np.testing.assert_allclose(np.array(z @ w.T), np.array(model(x)), atol=1e-6)
            if not tied:
                self.assertFalse(mx.allclose(w, head(self.folder, True)).item())
            # Two-token prompt. Independently query the model for each next token.
            got = per_token(z[1, 1:3], mx.array([7, 8]), w)
            ref = [
                float(nn.log_softmax(model(x[1:2, :i]))[0, -1, t])
                for i, t in [(2, 7), (3, 8)]
            ]
            np.testing.assert_allclose(np.array(got), ref, atol=1e-5)
            for kind in KINDS:
                seqs = compare(model, Residual(64, kind), [3, 4, 5], 6)
                self.assertEqual(seqs["cached"], seqs["full"])

    def test_score_and_loss(self):
        tok = {"a": {"options": [[1, 2], [3], [4, 5]]}}
        self.assertEqual(margins(tok, {"a": [-1, -2, -2, -4, -4]}), {"a": -1})
        self.assertEqual(margins(tok, {"a": [-1, -2, -2, -4, -4]}, True), {"a": 0.5})
        self.assertEqual(changes(["a"], {"a": 1}, {"a": 0})["lost"], 1)
        for bad in [[True] * 5, [0] * 4, [float("nan")] * 5, [1] * 5]:
            with self.assertRaises(ValueError):
                margins(tok, {"a": bad})
        example = (mx.zeros((2, 8)), mx.array([0, 1]), [1, 1])
        self.assertAlmostEqual(
            float(loss(Residual(8, "glu"), mx.zeros((2, 8)), example, example)),
            0.85,
            places=6,
        )

    def test_numeric_roundtrip_and_seed(self):
        matrix = mx.random.normal((64, 64)).astype(mx.bfloat16)
        s = next(assignments())
        data = {
            k: (mx.random.normal((7, 64)).astype(mx.bfloat16), mx.arange(7), [2, 2, 3])
            for k in s["train"] + ANCHORS
        }
        path = self.folder / "adapter.npz"
        for kind in KINDS:
            model, trace = train(data, matrix, s, kind)
            other, trace2 = train(data, matrix, s, kind)
            self.assertEqual(trace, trace2)
            self.assertEqual(digest(model), digest(other))
            self.assertEqual(
                sum(x.size for _, x in tree_flatten(model.parameters())), 192 * 64
            )
            save(model, path)
            revived = load(path, 64, kind)
            self.assertEqual(
                evaluate(data, matrix, model), evaluate(data, matrix, revived)
            )
            with self.assertRaises(ValueError):
                load(path, 63, kind)
            with np.load(path, allow_pickle=False) as a:
                bad = dict(a)
            for arr in [
                np.array([{}], dtype=object),
                np.full_like(bad["up.weight"], np.nan),
            ]:
                bad["up.weight"] = arr
                np.savez(path, **bad)
                with self.assertRaises(ValueError):
                    load(path, 64, kind)

    def test_overwriting_traced_parameters(self):
        layer = nn.Linear(3, 1, bias=False)
        x = mx.ones((1, 3))

        def forward(model, batch):
            return mx.sum(model(batch))

        def overwrite(params):
            layer.update(params)
            return mx.sum(layer(x))

        a, g = nn.value_and_grad(layer, forward)(layer, x)
        b, f = nn.value_and_grad(layer, overwrite)(layer.parameters())
        self.assertEqual(float(a), float(b))
        np.testing.assert_array_equal(np.array(g["weight"]), np.ones((1, 3)))
        np.testing.assert_array_equal(np.array(f["weight"]), np.zeros((1, 3)))

        # Passing a dictionary by itself does not overwrite any traced weights.
        def no_update(unused):
            return mx.sum(layer(x))

        _, q = nn.value_and_grad(layer, no_update)(layer.parameters())
        np.testing.assert_array_equal(np.array(q["weight"]), np.ones((1, 3)))

    def test_historical_sampling_and_objective(self):
        from long_run import objective, pack
        from adapter import margin
        from protocol import long_batches
        import random

        for s in list(assignments())[:5]:
            rng = random.Random(s["seed"])
            ix = list(range(31))
            rng.shuffle(ix)
            for kind in KINDS:
                schedule = list(long_batches(s, kind))
                self.assertEqual(len(schedule), 500)
                for sample, anchors in schedule:
                    self.assertEqual(sample, [IDS[i] for i in rng.sample(ix[:15], 5)])
                    self.assertEqual(anchors, rng.sample(ANCHORS, 3))
        model = Residual(64, "glu")
        matrix = mx.random.normal((64, 64))
        keys = sample + anchors
        data = {k: (mx.random.normal((7, 64)), mx.arange(7), [1, 3, 3]) for k in keys}
        result = objective(model, matrix, pack(data, keys))
        direct = sum(
            max(0, 1.5 - float(margin(model, matrix, data[k]))) for k in sample
        )
        direct += 2 * sum(
            max(0, 0.1 - float(margin(model, matrix, data[k]))) for k in anchors
        )
        self.assertAlmostEqual(float(result), direct / 8, places=4)
