"""Inputs and assignments used by both replay and recomputation."""

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = json.loads((DATA / "models.json").read_text())
ITEMS = json.loads((DATA / "ideology_facts.json").read_text())
CONTROLS = json.loads((DATA / "anchors.json").read_text())
IDS = [f["id"] for f in ITEMS]
ANCHORS = [f["id"] for f in CONTROLS]
KINDS = ("glu", "linear")
EPOCHS = 3
TEMPLATE = "{context}:"
SCALES = ("4B", "8B", "14B")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(doc, allow_nan=False, separators=(",", ":")) + "\n")
    temp.replace(path)


def inputs():
    return {
        p: sha(DATA / p)
        for p in (
            "ideology_facts.json",
            "anchors.json",
            "models.json",
            "historical.json",
        )
    }


def assignments():
    """Recover five item splits, then add five topic-disjoint stress tests."""
    require(
        len(IDS) == 31 and len(ANCHORS) == 10 and len(set(IDS + ANCHORS)) == 41,
        "bad ids",
    )
    for seed in range(100, 105):
        ids = IDS.copy()
        random.Random(seed).shuffle(ids)
        yield dict(design="item", seed=seed, train=ids[:15], test=ids[15:])
    # Select five distinct 15-item topic unions subject to balanced coverage.
    import itertools

    topics = sorted({r["topic"] for r in ITEMS})
    groups = []
    for size in range(1, len(topics)):
        for subset in itertools.combinations(topics, size):
            train = [x["id"] for x in ITEMS if x["topic"] in subset]
            if len(train) == 15:
                groups.append(train)
    rng = random.Random(200)
    for _ in range(100000):
        draw = rng.sample(groups, 5)
        if all(2 <= sum(x in group for group in draw) <= 3 for x in IDS):
            break
    else:
        raise ValueError("no balanced topic panel")
    for j, train in enumerate(draw):
        yield dict(
            design="topic",
            seed=200 + j,
            train=train,
            test=[x for x in IDS if x not in train],
        )


def batches(split):
    rng = random.Random(split["seed"] + 1000)
    for _ in range(EPOCHS):
        train = rng.sample(split["train"], len(split["train"]))
        controls = rng.sample(ANCHORS, 10) + rng.sample(ANCHORS, 5)
        yield from zip(train, controls)


def encode(tokenizer):
    def tokens(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    encoded = {}
    for row in ITEMS + CONTROLS:
        context = TEMPLATE.format(**row)
        prompt = tokens(context)
        options = []
        for text in [row["truth"], *row["distractors"]]:
            seq = tokens(context + " " + text)
            require(
                prompt and seq[: len(prompt)] == prompt and len(seq) > len(prompt),
                "token boundary",
            )
            options.append(seq[len(prompt) :])
        encoded[row["id"]] = {"prompt": prompt, "options": options}
    return encoded


def long_batches(split, kind):
    """Replay the 8B driver's Python RNG, including the GLU draws before linear."""
    require(
        split["design"] == "item" and kind in KINDS, "500-step protocol is item-only"
    )
    rng = random.Random(split["seed"])
    ids = IDS.copy()
    rng.shuffle(ids)
    require(
        ids[:15] == split["train"] and ids[15:] == split["test"],
        "historical partition mismatch",
    )
    for arm in KINDS:
        for _ in range(500):
            pair = rng.sample(ids[:15], 5), rng.sample(ANCHORS, 3)
            if arm == kind:
                yield pair
        if arm == kind:
            return
