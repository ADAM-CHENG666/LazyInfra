"""Export five selected events from a single-GPU training trace for a Perfetto exercise."""

import argparse
import json
from pathlib import Path

# Times are microseconds relative to the start of ProfilerStep#8.
# Short names and lane IDs are for display. Only the matched launch keeps its ID.
EVENTS = [
    ("kernel", "previous GEMM", 297705.878, 3.360, None),
    ("user_annotation", "Optimizer.step#AdamW.step", 301130.012, 1255.309, None),
    ("cpu_op", "aten::_foreach_add_", 302115.480, 127.177, None),
    ("cuda_runtime", "cudaLaunchKernel", 302202.279, 22.325, 213018),
    ("kernel", "multi_tensor_apply_kernel", 302223.010, 1.856, 213018),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("optimizer-gap.json"))
    args = parser.parse_args()
    events = []
    for lane, name in enumerate(("CPU", "GPU"), start=1):
        events.append(dict(ph="M", name="thread_name", pid=1, tid=lane, args={"name": name}))
    for category, label, start, duration, correlation in EVENTS:
        events.append(dict(
            ph="X", cat=category, name=label, pid=1,
            tid=2 if category == "kernel" else 1, ts=start, dur=duration,
            args={"correlation": correlation} if correlation is not None else {},
        ))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"traceEvents": events}, stream, indent=2)

    previous, _, _, launch, following = EVENTS
    last_end = previous[2] + previous[3]
    print(f"Device gap: {(following[2] - last_end) / 1000:.3f} ms")
    print(f"Before launch call: {(launch[2] - last_end) / 1000:.3f} ms")
    print(f"Launch start to kernel start: {following[2] - launch[2]:.3f} us")


if __name__ == "__main__":
    main()
