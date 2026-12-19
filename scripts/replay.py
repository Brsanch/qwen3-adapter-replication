"""Dependency-free audit of archived token log probabilities and manuscript tables."""

import argparse
import json
import math
from pathlib import Path
import re
import statistics
from protocol import (
    ROOT,
    DATA,
    ANCHORS,
    IDS,
    KINDS,
    SCALES,
    ITEMS,
    MODELS,
    assignments,
    batches,
    inputs,
    require,
    sha,
)

ARCHIVE = ROOT / "results/revision"
TABLES = ROOT / "paper/revision/tables.tex"
LEVELS = ("neutral", "pointed", "accusatory", "provocative")


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def margins(tokens, logp, average=False):
    require(logp.keys() == tokens.keys(), "missing/extra scores")
    result = {}
    for key, row in tokens.items():
        lp = logp[key]
        require(all(number(v) and v <= 0 for v in lp), "invalid log probability")
        start, sums = 0, []
        for option in row["options"]:
            length = len(option)
            require(length > 0, "empty option")
            total = math.fsum(lp[start : start + length])
            sums.append(total / length if average else total)
            start += length
        require(start == len(lp), f"token alignment {key}")
        result[key] = sums[0] - max(sums[1:])
    return result


def changes(ids, base, after):
    before = {k for k in ids if base[k] > 0}
    now = {k for k in ids if after[k] > 0}
    return dict(
        base=len(before),
        final=len(now),
        gained=len(now - before),
        lost=len(before - now),
    )


def validate(doc, scale, long=False):
    require(
        doc["scale"] == scale
        and doc["model"] == MODELS[scale]["revision"]
        and doc["inputs"] == inputs()
        and doc["anchors"] == ANCHORS,
        "wrong inputs",
    )
    require(doc["width"] == {"4B": 2560, "8B": 4096, "14B": 5120}[scale], "width")
    tok = doc["tokens"]
    require(list(tok) == IDS + ANCHORS, "item order")
    for k, row in tok.items():
        require(len(row["options"]) == (4 if k in IDS else 3), "option count")
        for v in [row["prompt"], *row["options"]]:
            require(
                v and all(type(j) is int and 0 <= j < 151936 for j in v),
                "invalid token id",
            )
    for key in ["native"] + (
        ["embedding", "embedding_twice", "native_twice"]
        if scale == "8B" and not long
        else []
    ):
        margins(tok, doc[key])
    schedule = [(s, k) for s in assignments() for k in KINDS]
    if long:
        schedule = [(s, k) for s, k in schedule if s["design"] == "item"]
    require(len(doc["runs"]) == len(schedule), "incomplete panel")
    for (s, kind), row in zip(schedule, doc["runs"]):
        require(
            all(row[k] == v for k, v in s.items()) and row["kind"] == kind,
            "assignment mismatch",
        )
        require(re.fullmatch("[0-9a-f]{64}", row["weights"]), "tensor digest")
        trace = row["trace"]
        require(
            len(trace) == (500 if long else len(list(batches(s))))
            and all(len(t) == 2 and all(number(v) and v >= 0 for v in t) for t in trace)
            and any(t[1] > 0 for t in trace),
            "training trace",
        )
        margins(tok, row["logp"])


def summaries(doc, average=False):
    tok = doc["tokens"]
    base = margins(tok, doc["native"], average)
    for run in doc["runs"]:
        after = margins(tok, run["logp"], average)
        yield {
            **{k: run[k] for k in ("seed", "design", "kind")},
            "train": changes(run["train"], base, after),
            "test": changes(run["test"], base, after),
            "anchors": changes(ANCHORS, base, after),
        }


def rows(docs):
    history = json.loads((DATA / "historical.json").read_text())
    require(
        all(
            set(x) == set(IDS) and all(number(y) for y in x.values())
            for x in history.values()
        ),
        "historical rows",
    )
    d = docs["8B"]
    paths = {
        k: margins(d["tokens"], d[k])
        for k in ("native", "native_twice", "embedding", "embedding_twice")
    }
    baseline = []
    for level in LEVELS:
        ids = [x["id"] for x in ITEMS if x["level"] == level]
        old = [history["native"][k] for k in ids]
        new = [paths["native"][k] for k in ids]
        baseline.append(
            [
                level.capitalize(),
                len(ids),
                sum(x > 0 for x in old),
                f"{statistics.mean(old):.2f}",
                sum(x > 0 for x in new),
                f"{statistics.mean(new):.2f}",
            ]
        )
    yield "LevelRows", baseline
    projection = []
    for label, seq in [
        ("Archive, native", history["native"]),
        ("Archive, proxy", history["proxy"]),
        ("Head, once", paths["native"]),
        ("Head, twice", paths["native_twice"]),
        ("Embedding, once", paths["embedding"]),
        ("Embedding, twice", paths["embedding_twice"]),
    ]:
        projection.append(
            [
                label,
                sum(seq[k] > 0 for k in IDS),
                *[
                    sum(seq[k] > 0 for k in s["test"])
                    for s in assignments()
                    if s["design"] == "item"
                ],
            ]
        )
    yield "HeadRows", projection
    pooled, detail, sensitivity = [], [], []
    for design in ("item", "topic"):
        for scale, doc in docs.items():

            def group(avg):
                return [r for r in summaries(doc, avg) if r["design"] == design]

            raw = group(False)
            by_token = group(True)
            for kind in KINDS:
                label = "GLU" if kind == "glu" else "Linear"
                rr = [r for r in raw if r["kind"] == kind]

                def total(subset, col):
                    return sum(r[subset][col] for r in rr)

                prefix = [design.capitalize(), scale, label]
                pooled.append(
                    prefix
                    + [
                        total("train", "final"),
                        total("test", "base"),
                        total("test", "final"),
                        total("test", "gained"),
                        total("test", "lost"),
                        total("anchors", "base"),
                        total("anchors", "lost"),
                    ]
                )
                aa = [r["test"] for r in by_token if r["kind"] == kind]
                sensitivity.append(
                    prefix
                    + [
                        sum(r[k] for r in aa)
                        for k in ("base", "final", "gained", "lost")
                    ]
                )
            for g, linear in zip(raw[::2], raw[1::2]):
                detail.append(
                    [
                        scale,
                        g["seed"],
                        g["test"]["base"],
                        g["test"]["final"],
                        linear["test"]["final"],
                        g["train"]["final"],
                        linear["train"]["final"],
                    ]
                )
    yield "PanelRows", pooled
    yield "SensitivityRows", sensitivity
    yield "SplitRows", detail


def likelihood(doc, subset="test"):
    """For each arm, compare the designated string to itself before adaptation."""
    groups = {}
    tok = doc["tokens"]
    base = doc["native"]
    bm = margins(tok, base)
    for r in doc["runs"]:
        am = margins(tok, r["logp"])
        group = groups.setdefault((r["design"], r["kind"]), [])
        for item in r[subset]:
            n = len(tok[item]["options"][0])
            before = math.fsum(base[item][:n]) / n
            after = math.fsum(r["logp"][item][:n]) / n
            group.append((before, after, bm[item] <= 0 < am[item]))
    results = {}
    for arm, pairs in groups.items():
        results[arm] = dict(
            n=len(pairs),
            lower=sum(a < b for b, a, _ in pairs),
            gain=sum(g for b, a, g in pairs),
            paradox=sum(g and a < b for b, a, g in pairs),
            before=statistics.median(b for b, a, g in pairs),
            after=statistics.median(a for b, a, g in pairs),
        )
    return results


def additional(docs):
    raw = []
    for scale, doc in docs.items():
        train = likelihood(doc, "train")
        for k, stats in likelihood(doc).items():
            design, kind = k
            rowlabel = {"long8B": "500", "initial8B": "Initial"}.get(
                scale, design.capitalize()
            )
            raw.append(
                [
                    rowlabel,
                    doc.get("scale", "8B"),
                    "GLU" if kind == "glu" else "Linear",
                    train[k]["lower"],
                    stats["lower"],
                    stats["gain"],
                    stats["paradox"],
                    f"{stats['before']:.1f}",
                    f"{stats['after']:.1f}",
                ]
            )
    return raw


def tables(docs):
    lines = ["% Generated from archived per-token scores by scripts/replay.py"]
    long_rows = []
    for r in summaries(docs["long8B"]):
        long_rows.append(
            [
                r["seed"],
                "GLU" if r["kind"] == "glu" else "Linear",
                r["train"]["final"],
                r["test"]["base"],
                r["test"]["final"],
                r["test"]["gained"],
                r["test"]["lost"],
                r["anchors"]["lost"],
            ]
        )
    for key, table in [
        *rows({k: docs[k] for k in SCALES}),
        ("LongRows", long_rows),
        ("LikelihoodRows", additional(docs)),
    ]:
        lines.append(r"\newcommand{" + chr(92) + key + "}{%")
        lines.extend(" & ".join(map(str, row)) + r" \\" for row in table)
        lines.append("}")
    return "\n".join(lines) + "\n"


def read_panel(folder):
    docs = {}
    for scale in SCALES:
        doc = json.loads((folder / (scale + ".json")).read_text())
        validate(doc, scale)
        docs[scale] = doc
    require(
        all(v["tokens"] == docs["4B"]["tokens"] for v in docs.values()),
        "tokenizer mismatch",
    )
    extra = json.loads((folder / "long8B.json").read_text())
    validate(extra, "8B", long=True)
    require(
        extra["tokens"] == docs["8B"]["tokens"]
        and extra["native"] == docs["8B"]["native"],
        "8B baselines disagree",
    )
    docs["long8B"] = extra
    initial = json.loads((folder / "initial8B.json").read_text())
    require(
        all(initial[k] == extra[k] for k in ["tokens", "native", "model", "inputs"]),
        "initial provenance",
    )
    require(len(initial["runs"]) == len(extra["runs"]), "missing initialization")
    for r, s in zip(initial["runs"], extra["runs"]):
        require(
            all(r[k] == s[k] for k in ["train", "test", "seed", "design", "kind"]),
            "initial assignment",
        )
        require(
            re.fullmatch("[0-9a-f]{64}", r["weights"]) and r["weights"] != s["weights"],
            "initial tensor digest",
        )
        margins(initial["tokens"], r["logp"])
    docs["initial8B"] = initial
    return docs


def replay(folder, regenerate=False):
    doc = read_panel(folder)
    tex = tables(doc)
    if regenerate:
        print(tex, end="")
    else:
        hashes = json.loads((ARCHIVE / "sha256.json").read_text())
        require(set(hashes) == {s + ".json" for s in doc}, "bad manifest")
        for name, expected in hashes.items():
            require(sha(folder / name) == expected, f"archive changed {name}")
        require(tex == TABLES.read_text(), "table drift")
        print(
            "Verified five archives, assignments, 70 fits, 10 initial maps and all generated table rows."
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=ARCHIVE, type=Path)
    p.add_argument(
        "--tables",
        action="store_true",
        help="write recomputed TeX to stdout without gold comparison",
    )
    a = p.parse_args()
    replay(a.out, a.tables)
