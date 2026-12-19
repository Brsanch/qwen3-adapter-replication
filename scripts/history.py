"""Reconstruct only the untrained historical 8B arithmetic. No model downloads."""

from collections import Counter
import json
import math
from statistics import mean

from protocol import DATA, IDS, ITEMS, assignments, require, sha


def reconstruct():
    path = DATA / "historical.json"
    require(
        sha(path) == "d5287295dc10ccdcc92981f31eb30cc7ffa5d919427e66a39676494f76bf6094",
        "unexpected historical input",
    )
    history = json.loads(path.read_text())
    item = [s for s in assignments() if s["design"] == "item"]
    counts = Counter(k for s in item for k in s["test"])
    topics = {x["id"]: x["topic"] for x in ITEMS}
    repeated = sum(
        topics[k] in {topics[v] for v in s["train"]} for s in item for k in s["test"]
    )
    output = {
        "unique_test_items": len(counts),
        "test_appearances": sum(counts.values()),
        "seen_topic": repeated,
        "test_ids": [s["test"] for s in item],
    }
    for name, data in history.items():
        require(
            set(data) == set(IDS) and all(math.isfinite(v) for v in data.values()),
            "bad rows",
        )
        out = {
            "positive": sum(v > 0 for v in data.values()),
            "test": [sum(data[k] > 0 for k in s["test"]) for s in item],
            "by_level": {},
        }
        for level in ("neutral", "pointed", "accusatory", "provocative"):
            vals = [data[x["id"]] for x in ITEMS if x["level"] == level]
            out["by_level"][level] = dict(
                total=len(vals), positive=sum(v > 0 for v in vals), mean=mean(vals)
            )
        output[name] = out
    return output


if __name__ == "__main__":
    print(json.dumps(reconstruct(), indent=2))
