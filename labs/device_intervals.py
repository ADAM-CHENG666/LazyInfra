"""Union of on-device intervals within a window, in ms. Standard library only."""

import argparse
import csv
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path


EXAMPLE = [
    ("compute", 0, 5),
    ("compute", 4, 9),
    ("comm", 7, 10),
    ("copy", 9, 9.5),
]


def measure(events, start, end):
    if not (isfinite(start) and isfinite(end) and start < end):
        raise ValueError("Expected a finite, positive time window")
    changes = defaultdict(Counter)
    for kind, a, b in events:
        if kind not in {"compute", "comm", "copy"}:
            raise ValueError(f"Unknown activity: {kind}")
        if not (isfinite(a) and isfinite(b) and a <= b):
            raise ValueError(f"Invalid interval: {a}–{b}")
        left, right = max(a, start), min(b, end)
        if left < right:
            changes[left][kind] += 1
            changes[right][kind] -= 1

    active = Counter()
    busy = overlap = alone = 0.0
    previous = start
    for t in sorted(changes):
        # Every interval between adjacent boundaries has a constant active set.
        duration = t - previous
        other = active["compute"] + active["copy"]
        if active["comm"] or other:
            busy += duration
        if active["comm"]:
            if other:
                overlap += duration
            else:
                alone += duration
        active.update(changes[t])
        previous = t
    return dict(busy=busy, idle=end - start - busy, comm_overlap=overlap, comm_only=alone)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            yield row["kind"], float(row["start_ms"]), float(row["end_ms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="One device, columns kind,start_ms,end_ms")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=12.0)
    args = parser.parse_args()
    events = read_csv(args.csv) if args.csv else EXAMPLE
    for kind, duration in measure(events, args.start, args.end).items():
        print(f"{kind:12s} {duration:6.3f} ms   {duration / (args.end - args.start):6.2%}")


if __name__ == "__main__":
    main()
