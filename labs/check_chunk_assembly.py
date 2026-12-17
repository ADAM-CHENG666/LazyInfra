"""Compare two ways of assembling a sequence. CPU PyTorch, no weights or data files."""

import torch
from torch.nn import functional as F


def assemble(x, width, variant):
    batch, length = x.shape
    padded = F.pad(x, (0, (-length) % width))
    chunks = padded.reshape(batch, -1, width)
    state = x.new_zeros(batch, 1)
    if variant == "slice":
        output = torch.zeros_like(chunks)
    elif variant == "stack":
        parts = []
    else:
        raise ValueError(variant)

    for index, chunk in enumerate(chunks.unbind(dim=1)):
        # A tiny recurrence, so the wrong order changes subsequent chunks too.
        values = chunk * 2 + state
        state = state + chunk.sum(dim=1, keepdim=True)
        if variant == "slice":
            output[:, index] = values
        else:
            parts.append(values)
    if variant == "stack":
        output = torch.stack(parts, dim=1)
    return output.flatten(1)[:, :length], state


def run(length, variant):
    x = torch.arange(1, length + 1, dtype=torch.float64).reshape(1, length)
    x.requires_grad_()
    output, state = assemble(x, width=4, variant=variant)
    # Position-specific weights make a block swap visible in the gradient.
    weights = torch.arange(1, length + 1, dtype=x.dtype)
    objective = (output * weights).sum() + state.sum()
    gradient, = torch.autograd.grad(objective, x)
    return output.detach(), state.detach(), gradient


def main():
    for length in (1, 4, 6, 8, 9):
        reference = run(length, "slice")
        candidate = run(length, "stack")
        for expected, actual in zip(reference, candidate):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print(f"length={length}: output, state, gradient OK")
        if length == 6:
            for label, values in zip(("output", "state", "gradient"), reference):
                print(label, values.tolist())


if __name__ == "__main__":
    main()
