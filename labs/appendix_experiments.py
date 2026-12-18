"""Small CPU experiments for Appendix A. Uses only the Python standard library."""

import argparse
from statistics import mean


def update():
    # For the loss (w - label)**2 / 2, one label contributes w - label.
    weight, learning_rate = 0.0, 0.1
    for name, groups, expected in (
        ("baseline", ([2], [0, 0, 0]), -0.5),
        ("regroup", ([2, 0], [0, 0]), -0.5),
        ("mask", ([2], []), -2.0),
        ("all masked", ([], []), None),
    ):
        gradients = [[weight - label for label in group] for group in groups]
        count = sum(map(len, groups))
        if count == 0:
            assert expected is None
            print(f"{name}: skip update, weight={weight:g}")
            continue
        gradient = sum(map(sum, gradients)) / count
        next_weight = weight - learning_rate * gradient
        assert gradient == expected
        print(f"{name}: gradient={gradient:g}, weight={next_weight:g}")
        if name == "baseline":
            rank_mean = mean(mean(group) for group in gradients)
            assert rank_mean == -1
            print(f"equal ranks: gradient={rank_mean:g}, weight={weight - learning_rate * rank_mean:g}")


def timing():
    for communication in (10, 40):
        # Both branches start at zero. The consumer waits for both.
        before = max(30, communication)
        after = max(0, communication)
        print(f"communication={communication} ms: consumer ready {before} -> {after} ms")

    steps, tokens_per_step = 20, 65_536
    base, candidate, repeat = 10.00, 9.60, 10.04  # Synthetic elapsed seconds.
    for name, seconds in (("A", base), ("B", candidate), ("A-repeat", repeat)):
        print(f"{name}: {1000 * seconds / steps:.0f} ms/step, "
              f"{steps * tokens_per_step / seconds:.0f} tokens/s")
    print(f"step time saved: {1 - candidate / base:.2%}")
    print(f"throughput gained: {base / candidate - 1:.2%}")


def summarize(rows):
    count = sum(frequency for _, frequency in rows)
    total = sum(value * frequency for value, frequency in rows)
    return count, total / count


def tools():
    replies = [("call-A", [(2, 6), (4, 6)]), ("call-B", [(3, 5), (5, 6)])]
    for order, expected_first in ((replies, 3.0), (replies[::-1], 45 / 11)):
        # Deliberately compare the first arrival with the reply for request A.
        first = summarize(order[0][1])
        by_id = {key: summarize(rows) for key, rows in order}
        assert by_id == {"call-A": (12, 3.0), "call-B": (11, 45 / 11)}
        assert first[1] == expected_first
        print(f"{order[0][0]} first: A by position={first[1]:.2f}, "
              f"A by ID={by_id['call-A'][1]:.2f}")
        for key in ("call-A", "call-B"):
            count, average = by_id[key]
            print(f"  {key}: count={count}, mean={average:.2f}")


if __name__ == "__main__":
    experiments = {"update": update, "timing": timing, "tools": tools}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=experiments)
    args = parser.parse_args()
    experiments[args.experiment]()
