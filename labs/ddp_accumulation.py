"""Two CPU ranks, one DDP bucket. Run with torchrun --standalone --nproc-per-node=2."""

from contextlib import nullcontext
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
from torch.nn.parallel import DistributedDataParallel as DDP


def count_and_average(calls, bucket):
    # Delegate to PyTorch's averaging hook. Count gradient buckets only.
    calls.append(bucket.index())
    return allreduce_hook(dist.group.WORLD, bucket)


def update(model, batches, total, defer_sync, mean_of_means):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with torch.no_grad():
        model.module.weight.fill_(1.0)
    optimizer.zero_grad(set_to_none=True)
    for index, x in enumerate(batches):
        early = index + 1 < len(batches)
        with model.no_sync() if defer_sync and early else nullcontext():
            # One scalar term w*x per supervised position. Its derivative is x.
            terms = model(x)
            if mean_of_means:
                loss = terms.mean() / len(batches)
            else:
                loss = terms.sum() * dist.get_world_size() / total
            loss.backward()
    grad = model.module.weight.grad.item()
    optimizer.step()
    return grad, model.module.weight.item()


def main():
    dist.init_process_group("gloo", timeout=timedelta(seconds=45))
    try:
        if dist.get_world_size() != 2:
            raise ValueError("Run with exactly two processes.")
        rank = dist.get_rank()
        # Two microbatches per rank. They have unequal numbers of valid positions.
        batch = torch.tensor([[2.0]]) if rank == 0 else torch.full((3, 1), 4.0)
        batches = [batch, batch.clone()]
        total = torch.tensor(sum(x.numel() for x in batches))
        dist.all_reduce(total)
        assert total.item() == 8
        model = DDP(torch.nn.Linear(1, 1, bias=False))
        calls = []
        model.register_comm_hook(calls, count_and_average)
        for label, defer, wrong in [
            ("sync_each", False, False),
            ("sync_last", True, False),
            ("wrong_mean", True, True),
        ]:
            calls.clear()
            grad, weight = update(model, batches, total.item(), defer, wrong)
            expected = [3.0, 0.70] if wrong else [3.5, 0.65]
            torch.testing.assert_close(torch.tensor([grad, weight]), torch.tensor(expected))
            assert len(calls) == (1 if defer else 2)
            if rank == 0:
                print(f"{label}: buckets={len(calls)} grad={grad:.2f} weight={weight:.2f}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
