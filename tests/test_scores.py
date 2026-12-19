"""Archive and partition checks independent of MLX."""

import json
import statistics
import unittest
from protocol import DATA, ITEMS, assignments
from replay import ARCHIVE, validate, margins, summaries


class Archive(unittest.TestCase):
    def test_reconstruction(self):
        archived = json.loads((DATA / "historical.json").read_text())
        ss = list(assignments())[:5]
        for name, total, held in (
            ("native", 14, [5, 10, 5, 8, 8]),
            ("proxy", 2, [2, 0, 1, 1, 1]),
        ):
            d = archived[name]
            self.assertEqual(sum(x > 0 for x in d.values()), total)
            self.assertEqual([sum(d[x] > 0 for x in s["test"]) for s in ss], held)
        for level, mean in zip(
            ["neutral", "pointed", "accusatory", "provocative"],
            [3.51, -3.40, -2.28, -6.51],
        ):
            group = [archived["native"][r["id"]] for r in ITEMS if r["level"] == level]
            self.assertEqual(round(statistics.mean(group), 2), mean)

    def test_bad_provenance(self):
        d = json.loads((ARCHIVE / "8B.json").read_text())
        validate(d, "8B")
        d["runs"][0]["test"][0] = d["runs"][0]["train"][0]
        with self.assertRaises(ValueError):
            validate(d, "8B")
        d = json.loads((ARCHIVE / "4B.json").read_text())
        d["runs"][0], d["runs"][1] = d["runs"][1], d["runs"][0]
        with self.assertRaises(ValueError):
            validate(d, "4B")
        d = json.loads((ARCHIVE / "14B.json").read_text())
        d["runs"].pop()
        with self.assertRaises(ValueError):
            validate(d, "14B")

    def test_scoring_and_completeness(self):
        d = json.loads((ARCHIVE / "8B.json").read_text())
        tokens = d["tokens"]
        self.assertEqual(
            sum(
                len(tokens[r["id"]]["options"][0])
                > min(map(len, tokens[r["id"]]["options"][1:]))
                for r in ITEMS
            ),
            28,
        )
        scored = margins(tokens, d["native"])
        for row in summaries(d):
            for k in ("test", "train", "anchors"):
                part = row[k]
                self.assertEqual(
                    part["final"] - part["base"], part["gained"] - part["lost"]
                )
        self.assertEqual(len(scored), 41)

    def test_rank_and_probability_are_distinct(self):
        from replay import likelihood

        doc = {
            "tokens": {"a": {"options": [[2, 3], [4]]}},
            "native": {"a": [-2, -2, -3]},
            "runs": [
                {
                    "design": "item",
                    "kind": "glu",
                    "test": ["a"],
                    "logp": {"a": [-3, -3, -8]},
                }
            ],
        }
        self.assertEqual(
            likelihood(doc)[("item", "glu")],
            dict(n=1, lower=1, gain=1, paradox=1, before=-2, after=-3),
        )
        doc["runs"][0]["logp"]["a"] = [-1, -1, -3]
        self.assertEqual(likelihood(doc)[("item", "glu")]["paradox"], 0)

    def test_short_fit_claims_from_token_slices(self):
        # Separate reduction path, avoiding the table helpers.
        import math
        from replay import read_panel

        docs = read_panel(ARCHIVE)

        def score(doc, k, scores):
            lengths = [len(opt) for opt in doc["tokens"][k]["options"]]
            start = 0
            lp = []
            for n in lengths:
                lp.append(math.fsum(scores[k][start : start + n]))
                start += n
            return lp[0], lp[0] > max(lp[1:])

        counts = [0, 0, 0, 0]
        for name in ["4B", "8B", "14B"]:
            doc = docs[name]
            for r in doc["runs"]:
                for key in ["train", "test"]:
                    for k in r[key]:
                        a, p = score(doc, k, doc["native"])
                        b, q = score(doc, k, r["logp"])
                        counts[0 if key == "train" else 1] += b < a
                        if key == "test" and not p and q:
                            counts[2] += 1
                            counts[3] += b < a
        self.assertEqual(counts, [900, 960, 104, 104])

    def test_all_options_on_rank_reversals(self):
        import math
        from replay import read_panel

        docs = read_panel(ARCHIVE)

        def sums(doc, k, scores):
            values = iter(scores[k])
            return [
                math.fsum(next(values) for _ in option)
                for option in doc["tokens"][k]["options"]
            ]

        counts = [0, 0]
        for name in ["4B", "8B", "14B", "long8B"]:
            doc = docs[name]
            for run in doc["runs"]:
                for k in run["test"]:
                    a, b = sums(doc, k, doc["native"]), sums(doc, k, run["logp"])
                    if a[0] <= max(a[1:]) and b[0] > max(b[1:]):
                        self.assertTrue(all(y < x for x, y in zip(a, b, strict=True)))
                        counts[int(name == "long8B")] += 1
        self.assertEqual(counts, [104, 22])

    def test_fitted_scores_versus_initial_maps(self):
        import math
        from replay import read_panel

        docs = read_panel(ARCHIVE)
        for key in ("8B", "long8B"):
            fitted = [r for r in docs[key]["runs"] if r["design"] == "item"]
            total = 0
            for init, r in zip(docs["initial8B"]["runs"], fitted, strict=True):
                self.assertEqual(
                    (init["seed"], init["kind"], init["test"]),
                    (r["seed"], r["kind"], r["test"]),
                )
                for item in r["test"]:
                    n = len(docs[key]["tokens"][item]["options"][0])
                    self.assertLess(
                        math.fsum(r["logp"][item][:n]),
                        math.fsum(init["logp"][item][:n]),
                    )
                    total += 1
            self.assertEqual(total, 160)
