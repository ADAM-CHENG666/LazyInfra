"""Replay the published Qwen3-8B LoRA protocol, offline, with the two CSVs beside this file."""

import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
MIN_GAIN = Decimal("0.01")
LIMITS = {"loss_max_abs": Decimal("0.05"), "grad_max_rel": Decimal("0.05"),
          "nll_delta": Decimal("0.02")}


def read_rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    value = Decimal(row[key])
    if not value.is_finite():
        raise ValueError(f"Nonfinite {key}: {row}")
    return value


def assess(rows, parent, validation=False):
    expected = [1, 2, 3, 4] if validation else [1, 2]
    if sorted(int(row["pair"]) for row in rows) != expected:
        raise ValueError("Missing or duplicate pair")
    if {row["parent"] for row in rows} != {parent} or len({row["candidate"] for row in rows}) != 1:
        raise ValueError("Unexpected parent or inconsistent candidate")
    updates, timed = (100, 98) if validation else (20, 16)
    gains, failed = [], set()
    for row in rows:
        if tuple(int(row[k]) for k in ("updates", "timed_steps", "timed_tokens")) != (updates, timed, timed * 1024):
            raise ValueError("Unexpected observation window")
        a, b = number(row, "formal_tgs_a"), number(row, "formal_tgs_b")
        if min(a, b) <= 0:
            raise ValueError("Nonpositive throughput")
        gains.append((b - a) / a)
        for key, limit in LIMITS.items():
            value = number(row, key)
            if key != "nll_delta" and value < 0:
                raise ValueError(f"Negative error: {key}")
            if abs(value) > limit:
                failed.add(key)
    if failed:
        return "reject_numeric:" + ",".join(sorted(failed)), gains
    if min(gains) < MIN_GAIN:
        return "keep_parent", gains
    return "pass_checks", gains


def exceptions_by_step(rows):
    if [int(row["step"]) for row in rows] != list(range(1, 101)):
        raise ValueError("Expected all 100 steps in order")
    for row in rows:
        a, b = number(row, "grad_norm_a"), number(row, "grad_norm_b")
        if a <= 0 or b < 0:
            raise ValueError("Check reference norm and absolute error separately")
        grad = abs(b - a) / a
        loss = abs(number(row, "loss_a") - number(row, "loss_b"))
        if grad > LIMITS["grad_max_rel"] or loss > LIMITS["loss_max_abs"]:
            yield int(row["step"]), grad, loss


def main():
    grouped = defaultdict(list)
    for row in read_rows("qwen8b_lora_pairs.csv"):
        grouped[row["round"]].append(row)
    validation = grouped.pop("validation")
    parent = "base"
    if len(grouped) != 7:
        raise ValueError("Expected seven trials")
    for i, key in enumerate(sorted(grouped), 1):
        if not key.startswith(f"trial-{i:03d}-"):
            raise ValueError("Unexpected trial order")
        rows = grouped[key]
        result, gains = assess(rows, parent)
        if result == "pass_checks":
            parent = rows[0]["candidate"]
        print(key, f"min={min(gains):+.2%}", result, "next=" + parent)
    if {row["candidate"] for row in validation} != {parent}:
        raise ValueError("Long run must check the final short-run candidate")
    result, gains = assess(validation, "base", validation=True)
    print("validation", f"median={median(gains):+.2%}", result)
    for step, grad, loss in exceptions_by_step(read_rows("qwen8b_lora_validation.csv")):
        print(f"pair 1 step={step} grad={grad:.2%} loss_abs={loss:.5f}")


if __name__ == "__main__":
    main()
