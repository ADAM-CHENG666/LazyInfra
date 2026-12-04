"""Reproduce the tutorial's arithmetic with only the Python standard library."""

from math import exp, isclose, log, sqrt
from statistics import mean, stdev


def close(actual, expected):
    if not isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
        raise AssertionError((actual, expected))


def dp_example():
    local = (((2, 6), (1, -1)), ((0, 0), (5, 10)))
    tokens = sum(count for rank in local for count, _ in rank)
    gradients = [sum(grad for _, grad in rank) for rank in local]
    ddp = mean(grad * len(local) / tokens for grad in gradients)
    close(ddp, 1.875)
    print("DP gradient:", ddp, "updated weight:", 1 - 0.1 * ddp)


def collective_example():
    source = [2, 3]
    output_adjoints = [[1, 2], [3, 4]]
    source_adjoints = [sum(column) for column in zip(*output_adjoints)]
    left = sum(x * g for rank in output_adjoints for x, g in zip(source, rank))
    right = sum(x * g for x, g in zip(source, source_adjoints))
    close(left, right)
    print("AllGather adjoint:", source_adjoints)


def operator_examples():
    x = [3, 4]
    dy = [1, 0]
    inv_rms = 1 / sqrt(mean(a * a for a in x))
    alignment = mean(a * b for a, b in zip(x, dy))
    dx = [inv_rms * d - a * inv_rms**3 * alignment for a, d in zip(x, dy)]
    close(dx[0], 8 / 12.5**1.5)
    close(dx[1], -6 / 12.5**1.5)

    logits = [0, log(2), log(3)]
    maximum = max(logits)
    weights = [exp(item - maximum) for item in logits]
    total = sum(weights)
    loss = maximum + log(total) - logits[2]
    close(loss, log(2))
    dlogits = [weight / total - (i == 2) for i, weight in enumerate(weights)]
    for gradient, expected in zip(dlogits, [1 / 6, 1 / 3, -1 / 2]):
        close(gradient, expected)
    print("RMSNorm dX:", dx, "CE loss:", loss, "CE dZ:", dlogits)


def batching_example():
    # Packed samples are block diagonal: sum over sample lengths, including diagonal.
    def pairs(length):
        return length * (length + 1) // 2

    two_short = 2 * pairs(16 * 1024)
    one_long = pairs(32 * 1024)
    assert (two_short, one_long) == (268_451_840, 536_887_296)
    print("Causal pairs, 2×16K and 1×32K:", two_short, one_long)


def row_dropout_example():
    partials = [2, 4]
    # p=0.5: a kept element scales by 2 in inverted dropout.
    shared_mask = [2, 2]
    independent_masks = [2, 0]
    shared_first = sum(x * m for x, m in zip(partials, shared_mask))
    after_sum = sum(partials) * shared_mask[0]
    independent_first = sum(x * m for x, m in zip(partials, independent_masks))
    assert shared_first == after_sum == 12
    assert independent_first == 4
    print("Dropout after SUM / shared first / independent first:",
          after_sum, shared_first, independent_first)


def attention_example():
    # The second KV block raises the running max; rescale the first one.
    new_max = log(3)
    old_scale = exp(-new_max)
    output = (2 * old_scale + 6) / (old_scale + 1)
    prob = [old_scale / (old_scale + 1), 1 / (old_scale + 1)]
    dscore = [p * (value - output) for p, value in zip(prob, [2, 6])]
    close(output, 5)
    close(dscore[0], -0.75)
    close(dscore[1], 0.75)
    print("Online softmax output and score gradients:", output, dscore)


def grpo_example():
    rewards = [0, 0, 1, 1]
    advantages = [(reward - mean(rewards)) / (stdev(rewards) + 1e-6)
                  for reward in rewards]
    counts = [2, 1, 1, 1, 3, 1, 2]
    owners = [0, 0, 1, 1, 2, 2, 3]
    ratios = [0.5, 1, 1.5, 1, 1.5, 0.5, 1]
    per_action = [-min(ratio * advantages[owner],
                       min(1.2, max(0.8, ratio)) * advantages[owner])
                  for owner, ratio in zip(owners, ratios)]
    token = sum(n * objective for n, objective in zip(counts, per_action)) / sum(counts)
    trajectory = mean(per_action)
    session = mean(sum(n * v for n, v, owner in zip(counts, per_action, owners) if owner == i)
                   / sum(n for n, owner in zip(counts, owners) if owner == i)
                   for i in range(len(rewards)))
    a = advantages[2]
    close(token, -a / 11)
    close(trajectory, 1.6 * a / 7)
    close(session, 11 * a / 480)
    kl = 0.1 * (0.5 - log(0.5) - 1)
    print("GRPO policy token/trajectory/session:", token, trajectory, session,
          "uniform KL penalty:", kl)


if __name__ == "__main__":
    dp_example()
    collective_example()
    operator_examples()
    batching_example()
    row_dropout_example()
    attention_example()
    grpo_example()
