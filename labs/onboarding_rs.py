"""图 24.11。用两个 CPU 进程核对连续两次 ReduceScatter 的结果。"""
import os
from datetime import timedelta

import torch
import torch.distributed as dist


def check(rank, asynchronous):
    base = torch.tensor([1., 2., 3., 4.]) * (1 if rank == 0 else 10)
    expected = torch.tensor([[11., 22.], [33., 44.]])[rank]
    inputs = [base, 100 * base]
    outputs = [torch.empty_like(expected) for _ in inputs]

    # 两次操作各用一组缓冲区。异步提交后保留所有张量，等到操作完成再读取。
    pending = []
    for x, y in zip(inputs, outputs):
        work = dist.reduce_scatter_tensor(y, x, op=dist.ReduceOp.SUM, async_op=asynchronous)
        if asynchronous:
            pending.append(work)
    for work in pending:
        work.wait()

    torch.testing.assert_close(outputs[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(outputs[1], 100 * expected, rtol=0, atol=0)
    return outputs


if __name__ == "__main__":
    if os.environ.get("WORLD_SIZE") != "2":
        raise SystemExit("python -m torch.distributed.run --standalone --nproc-per-node=2 labs/onboarding_rs.py")
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        rank = dist.get_rank()
        sync = check(rank, asynchronous=False)
        first, second = check(rank, asynchronous=True)
        torch.testing.assert_close([first, second], sync, rtol=0, atol=0)
        line = f"R{rank} sync=async first={first.tolist()} second={second.tolist()}"
        print(line + "\n", end="", flush=True)
    finally:
        dist.destroy_process_group()
