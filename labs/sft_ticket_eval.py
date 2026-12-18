"""Compare two sets of generated tickets on the same examples (standard library).

python labs/sft_ticket_eval.py [predictions.jsonl]
Each line: {"id": "1", "expected": {"order": null, "intent": "refund"},
            "before": "...", "after": "..."}  # raw model responses, not parsed objects
"""
import json
import sys
from collections import Counter
from pathlib import Path


def valid_schema(obj):
    return (isinstance(obj, dict) and set(obj) == {"order", "intent"}
            and (obj["order"] is None or isinstance(obj["order"], str))
            and obj["intent"] in ("track", "refund", "other"))


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def grade(raw, expected):
    try:
        obj = json.loads(raw, object_pairs_hook=unique_keys)
    except (ValueError, RecursionError):
        return "parse"
    if not valid_schema(obj):
        return "schema"
    return "correct" if obj == expected else "value"


def compare(rows):
    seen = set()
    scores, changes = Counter(), Counter()
    for row in rows:
        key, gold = row["id"], row["expected"]
        if key in seen or not valid_schema(gold):
            raise ValueError(f"duplicate id or invalid annotation: {key}")
        seen.add(key)
        group = "missing" if gold["order"] is None else "present"
        before, after = [grade(row[name], gold) for name in ("before", "after")]
        for name, result in (("before", before), ("after", after)):
            scores[name, result] += 1
        changes[group, before == "correct", after == "correct"] += 1
    if not seen:
        raise ValueError("empty evaluation set")
    for name in ("before", "after"):
        print(name, *(f"{k}={scores[name, k]}" for k in ("parse", "schema", "value", "correct")))
    for group in ("present", "missing"):
        print(group, f"both={changes[group, True, True]}",
              f"fixed={changes[group, False, True]}", f"lost={changes[group, True, False]}",
              f"neither={changes[group, False, False]}")


def example():
    # Hand-written counterexample, not results from a training run.
    for i in range(10):
        gold = {"order": str(i) if i < 6 else None, "intent": "refund"}
        good = json.dumps(gold, ensure_ascii=False)
        before = {4: "结果是 " + good, 5: '{"intent":"refund"}'}.get(i, good)
        after = json.dumps(dict(gold, order="37")) if i >= 8 else good
        yield {"id": str(i), "expected": gold, "before": before, "after": after}


if __name__ == "__main__":
    if len(sys.argv) == 1:
        compare(example())
    else:
        with Path(sys.argv[1]).open(encoding="utf-8") as f:
            compare(json.loads(line) for line in f if line.strip())
