"""Run a tiny pre-norm decoder on CPU with python3 tiny_decoder.py."""
from math import cos, exp, isclose, log, sin, sqrt
from random import Random


def matrix(rng, rows, columns):
    return [[rng.uniform(-0.5, 0.5) for _ in range(columns)] for _ in range(rows)]


def dot(left, right):
    assert len(left) == len(right)
    return sum(x * y for x, y in zip(left, right))


def linear(row, weights):
    return [dot(row, column) for column in zip(*weights)]


def rmsnorm(row):
    scale = sqrt(dot(row, row) / len(row) + 1e-5)
    return [x / scale for x in row]  # Learned norm weights are all one.


def rotate(pair, position):
    # With head_dim=2, the only angular frequency is 1 radian per position.
    a, b = pair
    return [a * cos(position) - b * sin(position),
            a * sin(position) + b * cos(position)]


def softmax(scores):
    peak = max(scores)
    weights = [exp(x - peak) for x in scores]
    total = sum(weights)
    return [w / total for w in weights]


class TinyDecoder:
    def __init__(self):
        rng = Random(19)
        # Five tokens; residual width four; two query heads share one KV head.
        self.embedding = matrix(rng, 5, 4)
        self.query = matrix(rng, 4, 4)
        self.key = matrix(rng, 4, 2)
        self.value = matrix(rng, 4, 2)
        self.attention_out = matrix(rng, 4, 4)
        self.gate = matrix(rng, 4, 6)
        self.up = matrix(rng, 4, 6)
        self.down = matrix(rng, 6, 4)
        self.lm_head = matrix(rng, 4, 5)

    def hidden_states(self, ids):
        inputs = [self.embedding[token] for token in ids]
        normed = [rmsnorm(row) for row in inputs]
        keys = [rotate(linear(row, self.key), pos) for pos, row in enumerate(normed)]
        values = [linear(row, self.value) for row in normed]
        hidden = []
        for pos, row in enumerate(normed):
            queries = linear(row, self.query)
            joined = []
            for offset in (0, 2):
                q = rotate(queries[offset:offset + 2], pos)
                # Each head reads precisely the keys from the visible prefix.
                probs = softmax([dot(q, k) / sqrt(2) for k in keys[:pos + 1]])
                for channel in range(2):
                    joined.append(sum(p * values[t][channel] for t, p in enumerate(probs)))
            residual = [x + y for x, y in zip(inputs[pos], linear(joined, self.attention_out))]
            normalized = rmsnorm(residual)
            gated = [g / (1 + exp(-g)) * u for g, u in
                     zip(linear(normalized, self.gate), linear(normalized, self.up))]
            output = [x + y for x, y in zip(residual, linear(gated, self.down))]
            hidden.append(rmsnorm(output))
        return hidden

    def forward(self, ids):
        return [linear(row, self.lm_head) for row in self.hidden_states(ids)]

    def loss(self, ids):
        predictions = self.forward(ids)
        terms = [-log(softmax(row)[target]) for row, target in zip(predictions, ids[1:])]
        return sum(terms) / len(terms)


def main():
    model = TinyDecoder()
    ids = [0, 2, 1, 4]
    logits = model.forward(ids)
    assert logits[:3] == model.forward([0, 2, 1, 3])[:3]
    print("visible key counts per query:", [1, 2, 3, 4])
    print("targets:", ids[1:], "logits shape:", [len(logits), len(logits[0])])

    # Train one existing entry of the untied LM head, W[0, 2].
    # Its contribution is hidden[t][0] * (p_t(2) - indicator(target == 2)).
    hidden = model.hidden_states(ids)
    grad = sum(row[0] * (softmax(scores)[2] - (target == 2))
               for row, scores, target in zip(hidden, logits, ids[1:])) / (len(ids) - 1)
    weight = model.lm_head[0][2]
    before = model.loss(ids)
    epsilon = 1e-5
    model.lm_head[0][2] = weight + epsilon
    plus = model.loss(ids)
    model.lm_head[0][2] = weight - epsilon
    minus = model.loss(ids)
    numerical = (plus - minus) / (2 * epsilon)
    assert isclose(grad, numerical, rel_tol=1e-7, abs_tol=1e-9)
    model.lm_head[0][2] = weight - 0.1 * grad
    after = model.loss(ids)
    assert after < before
    print(f"LM head gradient: {grad:.8f}; finite difference: {numerical:.8f}")
    print(f"mean loss before/after one weight update: {before:.8f} / {after:.8f}")


if __name__ == "__main__":
    main()
