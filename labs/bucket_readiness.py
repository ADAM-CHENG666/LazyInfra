"""Compare two legal bucket orders on a single serialized link (CPU, Python 3)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Transfer:
    bucket: str
    ready: tuple
    start: int
    end: int


def schedule(order, rank_ready, duration):
    """Return a conservative model; an entire transfer starts after all peers arrive."""
    link_free = 0
    transfers = []
    for bucket in order:
        times = tuple(rank.get(bucket) for rank in rank_ready)
        if None in times:
            missing = [i for i, time in enumerate(times) if time is None]
            raise ValueError(f"{bucket} lacks a readiness event on rank(s) {missing}")
        start = max(link_free, *times)
        link_free = start + duration[bucket]
        transfers.append(Transfer(bucket, times, start, link_free))
    return transfers


def main():
    arrivals = [{"A": 2, "B": 7}, {"A": 9, "B": 4}]
    duration = {"A": 3, "B": 3}
    for order, expected_end in [("AB", 15), ("BA", 13)]:
        transfers = schedule(order, arrivals, duration)
        print("Common collective order:", " -> ".join(order))
        for t in transfers:
            print(f"  {t.bucket}: local ready {t.ready} ms; transfer [{t.start}, {t.end}) ms")
        assert transfers[-1].end == expected_end

    local_orders = ["".join(sorted(ready, key=ready.get)) for ready in arrivals]
    assert local_orders == ["AB", "BA"]
    print("Independent earliest-first orders disagree:", local_orders)

    # A local zero is a gradient value; it does not imply that the reducer ran a hook.
    try:
        schedule("AB", [arrivals[0], {"B": 4}], duration)
    except ValueError as error:
        print(error)
    else:
        raise AssertionError("An unused branch was silently treated as ready")


if __name__ == "__main__":
    main()
