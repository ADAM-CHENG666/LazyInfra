"""Run with torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29914 ddp_unused_cpu.py."""
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


class TwoBranches(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.text = torch.nn.Parameter(torch.tensor(1.))
        self.vision = torch.nn.Parameter(torch.tensor(1.))

    def forward(self, vision_coefficient):
        if vision_coefficient is None:
            return self.text * 1.
        return self.text + self.vision * vision_coefficient


def main():
    dist.init_process_group("gloo", timeout=timedelta(seconds=45))
    try:
        if dist.get_world_size() != 2:
            raise ValueError("This example requires exactly two processes.")
        rank = dist.get_rank()
        model = DistributedDataParallel(TwoBranches(), find_unused_parameters=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        first, last = (2., 4.) if rank == 0 else (3., None)

        # Keep both the forward and backward of the first microbatch inside no_sync.
        with model.no_sync():
            model(first).backward()
        local_vision = model.module.vision.grad.item()
        # On rank 1 the last forward does not even read the vision parameter.
        model(last).backward()
        grad_text = model.module.text.grad.item()
        grad_vision = model.module.vision.grad.item()
        torch.testing.assert_close(model.module.text.grad, torch.tensor(2.))
        torch.testing.assert_close(model.module.vision.grad, torch.tensor(4.5))
        optimizer.step()
        torch.testing.assert_close(model.module.vision, torch.tensor(0.55))
        row = torch.tensor([local_vision, grad_text, grad_vision, model.module.vision.item()])
        rows = [torch.empty_like(row) for _ in range(2)]
        dist.all_gather(rows, row)
        if rank == 0:
            print("rank | vision after first microbatch | final dText | final dVision | updated vision")
            for owner, values in enumerate(rows):
                print(owner, *(f"{value:.2f}" for value in values.tolist()), sep=" | ")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
