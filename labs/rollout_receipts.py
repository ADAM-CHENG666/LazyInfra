"""CPU lab: reconstruct a two-response group after retries and out-of-order callbacks."""
from statistics import mean, pstdev


def materialize(selected_attempts, events):
    # This exercise admits one attempt per slot. Selection is persisted upstream.
    rows = {}
    for slot, attempt, reward in events:
        if slot not in selected_attempts:
            raise ValueError(f"Unknown slot {slot} in this group")
        if attempt != selected_attempts[slot]:
            continue
        if slot in rows and rows[slot] != reward:
            raise ValueError(f"Conflicting score for slot {slot}, attempt {attempt}")
        rows[slot] = reward
    if rows.keys() != selected_attempts.keys():
        raise ValueError("Group incomplete: hold it until selected scores are known")
    return [rows[slot] for slot in sorted(rows)]


def normalized(rewards):
    # This exercise uses population SD and assigns zero relative credit to a constant group.
    if not rewards:
        raise ValueError("A group needs at least one selected score")
    center, spread = mean(rewards), pstdev(rewards)
    if spread == 0:
        return [0.0] * len(rewards)
    return [(reward - center) / spread for reward in rewards]


def main():
    choices = {"A": 2, "B": 1}
    receipts = [("A", 2, 1), ("B", 1, 0), ("A", 1, 0), ("A", 2, 1)]
    scores = materialize(choices, receipts)
    replayed = materialize(choices, reversed(receipts))
    assert scores == replayed == [1, 0]
    assert normalized(scores) == [1, -1]
    assert normalized([1, 1]) == [0.0, 0.0]
    duplicates = scores + [scores[0]]
    print("Selected scores and advantages:", scores, normalized(scores))
    print("Reversed scores and advantages:", replayed, normalized(replayed))
    print("A duplicated: scores and advantages:", duplicates,
          [round(x, 4) for x in normalized(duplicates)])
    for invalid in (receipts[:1], receipts + [("A", 2, 0)]):
        try:
            materialize(choices, invalid)
        except ValueError as error:
            print("Rejected:", error)
        else:
            raise AssertionError("Invalid group was silently accepted")


if __name__ == "__main__":
    main()
