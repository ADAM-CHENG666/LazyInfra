"""Two logical ranks on CPU. Run: python3 parallel_example.py"""
from math import exp, isclose


def linear(rows, weight):
    return [[sum(a * b for a, b in zip(row, col))
             for col in zip(*weight)] for row in rows]


def attention_score(query, key):
    return sum(a * b for a, b in zip(query, key)) / len(query) ** 0.5


def local_attention_state(query, keys_and_values):
    scores = [attention_score(query, key) for key, _ in keys_and_values]
    maximum = max(scores)
    weights = [exp(score - maximum) for score in scores]
    weighted_value = sum(weight * value for weight, (_, value)
                         in zip(weights, keys_and_values))
    return maximum, sum(weights), weighted_value


def run():
    inputs = [[1, 2], [2, 1], [1, 0], [0, 1]]
    weight = [[2, 1], [1, 3]]
    reference = linear(inputs, weight)

    # Column TP: every rank sees all tokens, owns one output feature.
    columns = [linear(inputs, [[row[i]] for row in weight]) for i in range(2)]
    reconstructed = [a + b for a, b in zip(*columns)]
    assert reconstructed == reference
    print("Column TP, local features:", columns)

    # Each token shard owns both features after redistribution.
    seq_shards = [reconstructed[:2], reconstructed[2:]]
    assert seq_shards[0] + seq_shards[1] == reference
    print("Sequence layout, complete token rows:", seq_shards)

    # Data parallel workers minimize the same global token-mean objective.
    # Per-token loss = 0.5 * sum_b output[b]**2, so dL/dW[a,b] = x[a] * output[b].
    def gradient_sum(rows):
        outputs = linear(rows, weight)
        return [[sum(x[a] * y[b] for x, y in zip(rows, outputs))
                 for b in range(2)] for a in range(2)]

    shards = [inputs[:1], inputs[1:]]
    gradients = [gradient_sum(rows) for rows in shards]
    average = [[sum(g[a][b] for g in gradients) / len(inputs)
                for b in range(2)] for a in range(2)]
    assert average == [[v / len(inputs) for v in row]
                       for row in gradient_sum(inputs)]
    local_means_equal_weight = [
        [sum(g[a][b] / len(rows) for g, rows in zip(gradients, shards)) / len(shards)
         for b in range(2)] for a in range(2)]
    assert not isclose(local_means_equal_weight[0][1], average[0][1])
    print("DP valid counts:", list(map(len, shards)), "global gradient:", average)
    print("W[0,1] gradient, incorrect equal weight:", local_means_equal_weight[0][1])

    # CP: the last query sees all four keys under a causal mask.
    query = inputs[-1]
    pairs = list(zip(inputs, [1., 3., 2., 4.]))
    states = [local_attention_state(query, part) for part in (pairs[:2], pairs[2:])]
    maximum = max(m for m, _, _ in states)
    denominator = sum(exp(m - maximum) * d for m, d, _ in states)
    numerator = sum(exp(m - maximum) * n for m, _, n in states)
    _, total, weighted = local_attention_state(query, pairs)
    assert isclose(numerator / denominator, weighted / total)
    print("CP, local states:", states, "last-token attention:", numerator / denominator)


if __name__ == "__main__":
    run()
