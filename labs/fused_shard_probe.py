"""CPU lab: a reversible but incorrect TP mapping for a fused SwiGLU weight."""
from math import exp, isclose


def project(rows, x):
    return [sum(w * v for w, v in zip(row, x)) for row in rows]


def activate(gate, up):
    return [g / (1.0 + exp(-g)) * u for g, u in zip(gate, up)]


def local_forward(shard, x):
    # Runtime contract on both ranks: local gate rows, then local up rows.
    half = len(shard) // 2
    return activate(project(shard[:half], x), project(shard[half:], x))


def main():
    gate = [(1, 0), (0, 2), (-1, 0), (0, -2)]
    up = [(3, 0), (0, 4), (5, 0), (0, 6)]
    hf = gate + up
    # TP2, four intermediate features, two per rank.
    correct = [gate[:2] + up[:2], gate[2:] + up[2:]]
    broken = [hf[:4], hf[4:]]
    correct_export = correct[0][:2] + correct[1][:2] + correct[0][2:] + correct[1][2:]
    broken_export = broken[0] + broken[1]
    assert hf == correct_export == broken_export
    print("Both mappings pass the import/export round trip.")
    for x in ([1, 0], [0, 1]):
        expected = activate(project(gate, x), project(up, x))
        actual = local_forward(correct[0], x) + local_forward(correct[1], x)
        wrong = local_forward(broken[0], x) + local_forward(broken[1], x)
        assert all(isclose(a, b) for a, b in zip(actual, expected))
        mismatches = [i for i, (a, b) in enumerate(zip(wrong, expected)) if not isclose(a, b)]
        assert mismatches
        print(f"x={x}, expected={[round(v, 5) for v in expected]}, "
              f"broken={[round(v, 5) for v in wrong]}, divergent feature IDs={mismatches}")


if __name__ == "__main__":
    main()
