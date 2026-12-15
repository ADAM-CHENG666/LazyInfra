"""第 18 章。CPU PyTorch，无需下载模型。运行 python labs/sft_step.py。"""
import torch
from torch.nn import functional as F

# 把每个短语当作一个 token。两条样本分别有 2 和 6 个监督目标。
vocab = ["BOS", "猫喜欢吃", "ASSISTANT", "小鱼干", "EOS", "照着写", "甲", "乙", "丙", "丁", "戊"]
a = [0, 1, 2, 3, 4]
b = [0, 5, 2, 6, 7, 8, 9, 10, 4]
size = len(vocab)


def forward(samples, weight, *, isolate=True):
    ids = torch.tensor([token for sample in samples for token in sample])
    lengths = torch.tensor(list(map(len, samples)))
    segment = torch.arange(len(samples)).repeat_interleave(lengths)
    local = torch.cat([torch.arange(n) for n in lengths])
    labels = ids.masked_fill(local < 3, -100)  # 本例两条提示都占三格
    visible = torch.ones(len(ids), len(ids), dtype=torch.bool).tril()
    if isolate:
        visible &= segment[:, None] == segment[None, :]
    # 所有可见位置等权。小实验显式建方阵以便检查，不用于长序列训练。
    x = torch.eye(size, dtype=weight.dtype)[ids].requires_grad_()
    context = (visible.to(weight.dtype) @ x) / visible.sum(1, keepdim=True)
    logits = context @ weight
    targets = labels[1:]
    total = F.cross_entropy(logits[:-1], targets, reduction="sum")
    return total, int((targets != -100).sum()), logits, x


def check_gradients():
    w = torch.eye(size, dtype=torch.float64, requires_grad=True)
    loss, count, scores, x = forward([a], w)
    dz, dx = torch.autograd.grad(loss, (scores, x), retain_graph=True)
    assert count == 2 and dz.nonzero()[:, 0].unique().tolist() == [2, 3]
    assert dx[1].norm() > 0 and dx[-1].norm() == 0
    print("有梯度的预测行", dz.nonzero()[:, 0].unique().tolist())
    print("问题位置的输入梯度范数 %.6f" % dx[1].norm())
    other, n, ref, _ = forward([b], w)
    packed, k, joined, _ = forward([a, b], w)
    assert count + n == k == 8
    torch.testing.assert_close(joined[len(a):], ref)
    torch.testing.assert_close(packed, loss + other)
    grad = torch.autograd.grad(packed / k, w)[0]
    ga = torch.autograd.grad(loss, w)[0]
    gb = torch.autograd.grad(other, w)[0]
    torch.testing.assert_close(grad, (ga + gb) / k)
    wrong = (ga / count + gb / n) / 2
    assert not torch.allclose(grad, wrong)
    print("微批等权造成的最大梯度差 %.6f" % (wrong - grad).abs().max())
    leaked = forward([a, b], w, isolate=False)[2][len(a):]
    assert not torch.allclose(ref[2], leaked[2])
    print("取消隔离后 B 首个回答的最大分数差 %.6f" % (ref[2] - leaked[2]).abs().max().item())


def fit_one():
    w = torch.zeros(size, size, dtype=torch.float64, requires_grad=True)
    for step in range(101):
        total, count, _, _ = forward([a], w)
        loss = total / count
        if step in (0, 100):
            print("step=%d loss=%.6f" % (step, loss.item()))
        if step == 100:
            break
        grad = torch.autograd.grad(loss, w)[0]
        with torch.no_grad():
            w -= 2 * grad
    # 生成时只提供前缀，每次把刚选出的 token 放回输入。
    prefix = a[:3]
    with torch.no_grad():
        for _ in range(5):
            logits = forward([prefix], w)[2]
            prefix.append(int(logits[-1].argmax()))
            if prefix[-1] == 4:
                break
    print("生成", [vocab[i] for i in prefix[3:]])
    assert prefix == a


def lora():
    base = torch.eye(2)
    left = torch.tensor([[1.], [0.]], requires_grad=True)
    right = torch.zeros(1, 2, requires_grad=True)
    x = torch.tensor([[2., 1.]])
    for step in (1, 2):
        y = x @ base + (x @ left) @ right
        torch.testing.assert_close(y, x @ (base + left @ right))
        da, db = torch.autograd.grad(y.square().sum() / 2, (left, right))
        print(f"step={step} dA={da.flatten().tolist()} dB={db.flatten().tolist()}")
        assert (da.norm().item() == 0) == (step == 1) and db.norm() > 0
        with torch.no_grad():
            left -= 0.125 * da
            right -= 0.125 * db


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_gradients()
    fit_one()
    lora()
