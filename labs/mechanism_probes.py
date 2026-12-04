"""可在安装 PyTorch 的 CPU 环境运行。示例：python mechanism_probes.py gqa。"""
import argparse
import math

import torch
from torch.nn import functional as F

torch.set_default_dtype(torch.float64)
torch.manual_seed(17)


def check_packed_attention():
    tokens = torch.tensor([0, 1, 2, 0, 3, 4, 2])
    document = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    size = len(tokens)
    causal = torch.ones((size, size), dtype=torch.bool).tril()
    mask = causal & document[:, None].eq(document[None, :])
    embeddings = torch.randn(5, 4)
    proj = torch.randn(4, 5)

    def logits(ids, allowed):
        x = embeddings[ids]
        weights = (x @ x.T / 2).masked_fill(~allowed, -torch.inf).softmax(dim=-1)
        return weights @ x @ proj
    scores = logits(tokens, mask)
    targets = torch.tensor([1, 2, -100, 3, 4, 2, -100])
    left = logits(tokens[:3], mask[:3, :3])
    right = logits(tokens[3:], mask[3:, 3:])
    torch.testing.assert_close(scores, torch.cat([left, right]))
    expected = (F.cross_entropy(left[:-1], tokens[1:3], reduction="sum") +
                F.cross_entropy(right[:-1], tokens[4:], reduction="sum")) / 5
    torch.testing.assert_close(F.cross_entropy(scores, targets), expected)
    changed = tokens.clone()
    changed[1] = 4
    torch.testing.assert_close(scores[3:], logits(changed, mask)[3:])
    assert not torch.allclose(logits(tokens, causal)[3:], logits(changed, causal)[3:])
    leaked_targets = targets.clone()
    leaked_targets[2] = tokens[3]
    assert leaked_targets.ne(-100).sum() == 6
    assert not torch.isclose(F.cross_entropy(scores, leaked_targets), expected)
    print("Packing: 7 positions, 5 labels. Attention leak and label leak detected independently.")


def check_gqa_cache():
    q = torch.randn(1, 4, 5, 4)
    k = torch.randn(1, 2, 5, 4)
    v = torch.randn(1, 2, 5, 4)

    def rotate(x, positions):
        angles = positions[:, None] * torch.tensor([1., 0.1])
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * angles.cos() - b * angles.sin(),
                            a * angles.sin() + b * angles.cos()), dim=-1).flatten(-2)

    p = torch.arange(5)
    q, cached = rotate(q, p), rotate(k, p)
    def expand(x):
        return x.repeat_interleave(2, dim=1)

    def attend(query, key, value, causal):
        return F.scaled_dot_product_attention(query, expand(key), expand(value), is_causal=causal)
    full = attend(q, cached, v, True)
    prefix = cached[:, :, :-1]
    clean = torch.cat((prefix, cached[:, :, -1:]), dim=2)
    broken = torch.cat((rotate(prefix, p[:-1]), cached[:, :, -1:]), dim=2)
    torch.testing.assert_close(full[:, :, -1:], attend(q[:, :, -1:], clean, v, False))
    assert not torch.allclose(full[:, :, -1:], attend(q[:, :, -1:], broken, v, False))
    print("GQA: four Q/two KV heads. Full and cached final row match. Double rotation of cached K fails.")


def check_grad_consumers():
    x = torch.randn(3, 5, requires_grad=True)
    w = torch.randn(5, 4, requires_grad=True)
    up = torch.randn(3, 4)
    dx, dw = torch.autograd.grad(x @ w, (x, w), grad_outputs=up)
    torch.testing.assert_close(dx, up @ w.detach().T)
    torch.testing.assert_close(dw, x.detach().T @ up)
    # The scheduled dInput no longer needs original x, but the deferred dWeight does.
    mutated = x.detach().clone()
    mutated[1] += 2
    assert not torch.allclose(dw, mutated.T @ up)
    param = torch.nn.Parameter(torch.tensor([1.0]))
    unused = torch.nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.AdamW([param, unused], lr=0.1, weight_decay=0.1)
    param.grad = torch.tensor([0.])
    opt.step()
    torch.testing.assert_close(param.detach(), torch.tensor([0.99]))
    torch.testing.assert_close(unused.detach(), torch.tensor([1.0]))
    print("Deferred dWeight needs original input. AdamW explicit zero gives 0.99, None stays 1.")


def check_clipping_and_preferences():
    for ratio in (0.5, 0.8, 1., 1.2, 1.5):
        for advantage in (-1., 1.):
            clipped = min(ratio * advantage, min(1.2, max(.8, ratio)) * advantage)
            expected = min(ratio, 1.2) if advantage > 0 else -max(ratio, .8)
            assert math.isclose(clipped, expected)
    delta = torch.tensor(0., requires_grad=True)
    init_loss = -F.logsigmoid(0.2 * delta)
    g, = torch.autograd.grad(init_loss, delta)
    collapsed_loss = -F.logsigmoid(0.2 * (delta - delta))
    zero, = torch.autograd.grad(collapsed_loss, delta)
    assert math.isclose(init_loss.item(), math.log(2)) and math.isclose(collapsed_loss.item(), math.log(2))
    assert math.isclose(g.item(), -.1) and zero.item() == 0
    print("PPO clip tested at 10 points. DPO equal ln(2) losses with different gradients (-0.1 vs 0).")


if __name__ == "__main__":
    cases = {
        "packing": check_packed_attention,
        "gqa": check_gqa_cache,
        "backward": check_grad_consumers,
        "rl": check_clipping_and_preferences,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["all", *cases], nargs="?", default="all")
    selected = parser.parse_args().case
    for name, run in cases.items():
        if selected == "all" or selected == name:
            run()
