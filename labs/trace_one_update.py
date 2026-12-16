"""Capture one synthetic two-microbatch update. Run with PyTorch on CPU or CUDA."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function


def update(model, optimizer, batches, device):
    data = iter(batches)
    optimizer.zero_grad(set_to_none=True)
    for index in range(len(batches)):
        with record_function(f"microbatch-{index}"):
            with record_function("get_batch"):
                inputs, targets = next(data)
            with record_function("to_device"):
                inputs = inputs.to(device)
                targets = targets.to(device)
            with record_function("forward_loss"):
                predictions = model(inputs)
                # Both microbatches have exactly the same number of targets.
                loss = nn.functional.mse_loss(predictions, targets) / len(batches)
            with record_function("backward"):
                loss.backward()
    with record_function("update_weights"):
        optimizer.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=Path("one-update.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a new path with --output.")
    activities = [ProfilerActivity.CPU]
    if args.device == "cuda":
        if not torch.cuda.is_available() or ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            parser.error("CUDA tracing requires an available CUDA device and profiler support.")
        activities.append(ProfilerActivity.CUDA)

    torch.manual_seed(42)
    model = nn.Linear(32, 1).to(args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    batches = [(torch.randn(4, 32), torch.randn(4, 1)) for _ in range(2)]
    for _ in range(2):
        update(model, optimizer, batches, args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()

    with profile(activities=activities) as trace:
        with record_function("step-3"):
            update(model, optimizer, batches, args.device)
            if args.device == "cuda":
                with record_function("wait_for_device"):
                    torch.cuda.synchronize()
    trace.export_chrome_trace(str(args.output))
    labels = ("get_batch", "to_device", "forward_loss", "backward", "update_weights")
    counts = {row.key: row.count for row in trace.key_averages()}
    for label in labels:
        print(label, counts.get(label, 0))
    print("Trace:", args.output)


if __name__ == "__main__":
    main()
