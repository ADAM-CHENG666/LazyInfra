"""第 24 章。用两个 Python 进程对比 AdamW 连续更新与恢复更新。"""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def setup():
    w = torch.nn.Parameter(torch.tensor([0.25, -0.5], dtype=torch.float64))
    opt = torch.optim.AdamW([w], lr=0.05, foreach=False)
    schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    return w, opt, schedule


def update(w, opt, schedule, cursor):
    data = w.new_tensor([[1, 2], [3, -1], [1, -2], [-2, 1]])
    x = data[cursor % len(data)] + 0.1 * torch.randn_like(w)
    before = w.detach().clone()
    opt.zero_grad(set_to_none=True)
    loss = (w @ x - 1).square() / 2
    loss.backward()
    lr = opt.param_groups[0]["lr"]
    opt.step()
    schedule.step()
    return {"batch": cursor + 1, "x": x, "loss": loss.detach(), "grad": w.grad.clone(),
            "lr": lr, "delta": w.detach() - before}


def continuous(folder):
    torch.manual_seed(24)
    w, opt, schedule = setup()
    for cursor in range(3):
        update(w, opt, schedule, cursor)
    # 先写盘再继续，防止第四步原地更新改变内存中的 state_dict。
    torch.save({"w": w.detach(), "opt": opt.state_dict(), "schedule": schedule.state_dict(),
                "rng": torch.get_rng_state(), "cursor": 3}, folder / "step3.pt")
    torch.save([update(w, opt, schedule, i) for i in range(3, 6)], folder / "reference.pt")


def resume(folder, fault):
    state = torch.load(folder / "step3.pt", weights_only=True)
    w, opt, schedule = setup()
    with torch.no_grad():
        w.copy_(state["w"])
    schedule.load_state_dict(state["schedule"])
    opt.load_state_dict(state["opt"])
    torch.set_rng_state(state["rng"])
    cursor = state["cursor"]
    if fault == "lr":
        opt.param_groups[0]["lr"] *= 0.5
    if fault == "step":
        opt.state[w]["step"].zero_()
    if fault == "rng":
        torch.manual_seed(0)
    if fault == "cursor":
        cursor -= 1
    return [update(w, opt, schedule, cursor + i) for i in range(3 if fault == "none" else 1)]


def verify(folder):
    reference = torch.load(folder / "reference.pt", weights_only=True)
    ref = reference[0]
    cases = [("none", None), ("step", "delta"), ("rng", "x"), ("cursor", "batch"), ("lr", "lr")]
    for fault, expected in cases:
        replay = resume(folder, fault)
        if fault == "none":
            torch.testing.assert_close(replay, reference, rtol=0, atol=0)
            print("continuous 6 vs resume 3+3: steps 4-6 OK")
        got = replay[0]
        first = next((k for k in ref if not torch.equal(torch.as_tensor(got[k]),
                                                      torch.as_tensor(ref[k]))), None)
        assert first == expected, (fault, first)
        if fault == "lr":
            assert got["lr"] == ref["lr"] / 2 == 0.0125
            torch.testing.assert_close(got["grad"], ref["grad"], rtol=0, atol=0)
            torch.testing.assert_close(got["delta"], ref["delta"] / 2, rtol=1e-12, atol=1e-15)
        error = (got["delta"] - ref["delta"]).abs().max()
        assert (error.item() == 0) == (fault == "none")
        print(f"{fault:6} batch={got['batch']} loss={got['loss']:.8f} "
              f"lr={got['lr']:.4f} first={str(first):5} max_update_diff={error:.8f}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with TemporaryDirectory() as directory:
            continuous(Path(directory))
            subprocess.run([sys.executable, __file__, "--verify", directory], check=True)
    elif len(sys.argv) == 3 and sys.argv[1] == "--verify":
        verify(Path(sys.argv[2]))
    else:
        raise SystemExit("python labs/onboarding_resume.py")
