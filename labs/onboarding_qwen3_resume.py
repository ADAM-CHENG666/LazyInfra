"""Replay one Qwen3 update, then repeat with missing optimizer momentum."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from onboarding_qwen3 import convert, make_reference


def make_training():
    model = convert(make_reference(), distributed=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    return model, opt, sched


def train_step(model, opt, sched):
    ids = torch.randint(3, 128, (2, 4))
    opt.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    opt.step()
    sched.step()
    return ids, loss.detach()


def verify(drop_momentum):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model, opt, sched = make_training()
    train_step(model, opt, sched)

    with TemporaryDirectory() as folder:
        path = Path(folder) / "step-1.pt"
        torch.save({
            "step": 1,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "rng": torch.get_rng_state(),
        }, path)
        expected_lr = sched.get_last_lr()
        expected_epoch = sched.last_epoch
        expected_ids, expected_loss = train_step(model, opt, sched)

        restored, restored_opt, restored_sched = make_training()
        state = torch.load(path, weights_only=True)
        assert state["step"] == 1
        restored.load_state_dict(state["model"])
        restored_opt.load_state_dict(state["optimizer"])
        restored_sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        if drop_momentum:
            for slot in restored_opt.state.values():
                slot.pop("momentum_buffer", None)
        assert restored_sched.last_epoch == expected_epoch == state["step"]
        assert restored_sched.get_last_lr() == expected_lr == [0.05]
        assert [g["lr"] for g in restored_opt.param_groups] == expected_lr
        actual_ids, actual_loss = train_step(restored, restored_opt, restored_sched)

        assert torch.equal(actual_ids, expected_ids)
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
        assert restored_sched.get_last_lr() == sched.get_last_lr() == [0.025]
        errors = [(restored.state_dict()[key] - expected).abs().max().item()
                  for key, expected in model.state_dict().items()]
        if drop_momentum:
            assert max(errors) > 0
            print(f"no momentum: batch/loss/lr=OK max_weight_error={max(errors):.3e}")
        else:
            assert max(errors) == 0
            print("resume: batch/loss/lr/weights=OK")


if __name__ == "__main__":
    verify(drop_momentum=False)
    verify(drop_momentum=True)
