"""CPU example of top-2 MoE dispatch, combine, and gradients. Python 3."""
from math import exp, isclose


def routes(scores):
    # Indices break exact ties deterministically. Tests use strictly separated scores.
    selected = sorted(range(len(scores)), key=lambda e: (-scores[e], e))[:2]
    maximum = max(scores[e] for e in selected)
    weights = [exp(scores[e] - maximum) for e in selected]
    return [(e, w / sum(weights)) for e, w in zip(selected, weights)]


def dispatch(features, scores, scales):
    # Experts 0, 2 live on rank 0; experts 1, 3 on rank 1.
    inbox = [[], []]
    for token, row in enumerate(scores):
        for slot, (expert, gate) in enumerate(routes(row)):
            inbox[expert % 2].append((expert, token, slot, gate, features[token]))

    for messages in inbox:
        # Sorting creates batches of the same expert; destinations travel with values.
        messages.sort()
    return combine(inbox, scales, len(features)), inbox


def combine(inbox, scales, token_count, *, swap_e1=False):
    combined = [0.0] * token_count
    for messages in inbox:
        for expert, token, slot, gate, value in messages:
            # Negative control: swap only the two return addresses, not the inputs.
            target = 1 - token if swap_e1 and expert == 1 and token in (0, 1) else token
            combined[target] += gate * scales[expert] * value
    return combined


def backward(features, scores, scales, upstream, outputs):
    dx = [0.0] * len(features)
    ds = [0.0] * len(scales)
    dr = [[0.0] * len(scales) for _ in features]
    for t, row in enumerate(scores):
        for e, gate in routes(row):
            expert_output = scales[e] * features[t]
            dx[t] += upstream[t] * gate * scales[e]
            ds[e] += upstream[t] * gate * features[t]
            dr[t][e] = upstream[t] * gate * (expert_output - outputs[t])
    return dx, ds, dr


def main():
    x = [1.0, 2.0, -1.0]
    scores = [[3., 1., 0., -2.], [0., 3., 2., -1.], [2., -2., 4., 0.]]
    scales = [2.0, 0.5, -1.0, 3.0]
    upstream = [1.0, -0.25, 0.75]
    outputs, inbox = dispatch(x, scores, scales)
    reference = [sum(g * scales[e] * feature for e, g in routes(row))
                 for feature, row in zip(x, scores)]
    assert all(isclose(a, b) for a, b in zip(outputs, reference))
    swapped = combine(inbox, scales, len(x), swap_e1=True)
    changed = [i for i, (a, b) in enumerate(zip(swapped, reference)) if not isclose(a, b)]
    assert changed == [0, 1]
    dx, ds, dr = backward(x, scores, scales, upstream, outputs)

    def objective():
        y, _ = dispatch(x, scores, scales)
        return sum(a * b for a, b in zip(y, upstream))

    # Check each input, expert weight and router logit against central differences.
    def check(values, gradients):
        step = 1e-5
        for i, expected in enumerate(gradients):
            original = values[i]
            values[i] = original + step
            plus = objective()
            values[i] = original - step
            minus = objective()
            values[i] = original
            assert isclose((plus - minus) / (2 * step), expected,
                           rel_tol=1e-6, abs_tol=1e-8)

    check(x, dx)
    check(scales, ds)
    for row, grad_row in zip(scores, dr):
        check(row, grad_row)
    print("accepted routes per rank:", [len(mailbox) for mailbox in inbox])
    print("combined outputs:", [round(y, 6) for y in outputs])
    print("E1 returns swapped:", [round(y, 6) for y in swapped])
    print("gradient of unused expert 3:", ds[3])
    print("19 input, expert and router gradients checked")


if __name__ == "__main__":
    main()
