"""图 24.1 与 24.4。直接运行，或用 torchrun --standalone --nproc-per-node=2。"""
import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn import functional as F


def pairs():
    ids = [11, 12, 42, 2, 13, 12, 88, 2]
    ends = [0, 4, 8]
    for task in ("PT", "SFT"):
        rows = [(i, ids[i + 1]) for begin, end in zip(ends, ends[1:])
                for i in range(begin, end - 1) if task == "PT" or i > begin]
        assert len(rows) == (6 if task == "PT" else 4)
        assert all(i not in (3, 7) for i, _ in rows)
        if task == "SFT":
            labels = [-100, -100, 42, 2, -100, -100, 88, 2]
            assert rows == [(i, y) for i, y in enumerate(labels[1:]) if y != -100]
        print(task, rows)


def shard(source, rank, broken):
    if broken:
        return source.chunk(2)[rank]
    gate, up = source.chunk(2)
    return torch.cat([gate.chunk(2)[rank], up.chunk(2)[rank]])


def export(parts, broken):
    if broken:
        return torch.cat(parts)
    return torch.cat([part.chunk(2)[branch] for branch in (0, 1) for part in parts])


def experiment(distributed, broken):
    # 参考端保留原始两路矩阵，不调用待测的分片函数。
    x = torch.tensor([1., 0., 0.], requires_grad=True)
    gate = torch.zeros(4, 3)
    gate[:, 0] = torch.arange(1., 5.)
    up = 10 * gate
    down = torch.zeros(3, 4)
    down[0] = torch.arange(1., 5.)
    gate.requires_grad_()
    up.requires_grad_()
    down.requires_grad_()
    ref = down @ (F.silu(gate @ x) * (up @ x))
    ref[0].backward()
    source = torch.cat([gate, up]).detach()
    parts = [shard(source, r, broken) for r in range(2)]
    torch.testing.assert_close(export(parts, broken), source, rtol=0, atol=0)
    ranks = [dist.get_rank()] if distributed else [0, 1]
    output = torch.zeros_like(ref)
    dx = torch.zeros_like(x)
    for rank in ranks:
        local_x = x.detach().clone().requires_grad_()
        local = parts[rank].clone().requires_grad_()
        cols = slice(2 * rank, 2 * rank + 2)
        proj = down.detach()[:, cols].clone().requires_grad_()
        g, u = (local @ local_x).chunk(2)
        y = proj @ (F.silu(g) * u)
        # L = sum_r y_r[0]，故每个局部输出的上游梯度都是 [1,0,0]。
        y[0].backward()
        output += y.detach()
        dx += local_x.grad
        if not broken:
            expected = torch.cat([gate.grad[cols], up.grad[cols]])
            torch.testing.assert_close(local.grad, expected)
            torch.testing.assert_close(proj.grad, down.grad[:, cols])
    if distributed:
        dist.all_reduce(output)
        dist.all_reduce(dx)
    if broken:
        assert not torch.allclose(output, ref)
    else:
        torch.testing.assert_close(output, ref)
        torch.testing.assert_close(dx, x.grad)
    if ranks[0] == 0:
        print(f"broken={broken} roundtrip=True y[0]={output[0]:.4f} dx[0]={dx[0]:.4f}")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    multi = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if multi:
        dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        if multi and dist.get_world_size() != 2:
            raise ValueError("需要两个进程")
        if not multi or dist.get_rank() == 0:
            pairs()
        for broken in (False, True):
            experiment(multi, broken)
    finally:
        if multi:
            dist.destroy_process_group()
