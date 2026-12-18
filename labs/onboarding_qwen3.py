"""Qwen3 MLP tensor parallelism on CPU. No model downloads.

python onboarding_qwen3.py
python -m torch.distributed.run --standalone --nproc-per-node=2 onboarding_qwen3.py
"""
import copy
import os
from datetime import timedelta
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM


class CopyToTP(torch.autograd.Function):
    """The replicated input receives a gradient contribution from each shard."""
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        total = grad.contiguous().clone()
        dist.all_reduce(total)
        return total


class SumFromTP(torch.autograd.Function):
    """Each rank evaluates the same loss. Do not sum its gradient a second time."""
    @staticmethod
    def forward(ctx, x):
        total = x.clone()
        dist.all_reduce(total)
        return total

    @staticmethod
    def backward(ctx, grad):
        return grad


def split(mlp, rank, broken):
    gate = mlp.gate_proj.weight.chunk(2, dim=0)[rank]
    up = mlp.up_proj.weight.chunk(2, dim=0)[rank]
    down = mlp.down_proj.weight.chunk(2, dim=1)[rank]
    return torch.cat((up, gate) if broken else (gate, up)), down


class ParallelMLP(nn.Module):
    def __init__(self, source, distributed, broken=False):
        super().__init__()
        self.distributed = distributed
        self.ranks = [dist.get_rank()] if distributed else [0, 1]
        self.fc1, self.fc2 = nn.ParameterList(), nn.ParameterList()
        for rank in self.ranks:
            fused, down = split(source, rank, broken)
            self.fc1.append(nn.Parameter(fused.detach().clone()))
            self.fc2.append(nn.Parameter(down.detach().clone()))

    def forward(self, x):
        if self.distributed:
            x = CopyToTP.apply(x)
        parts = []
        for fused, down in zip(self.fc1, self.fc2):
            gate, up = F.linear(x, fused).chunk(2, dim=-1)
            parts.append(F.linear(F.silu(gate) * up, down))
        return SumFromTP.apply(parts[0]) if self.distributed else sum(parts)


def make_reference():
    config = Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, tie_word_embeddings=False, use_cache=False,
        bos_token_id=1, eos_token_id=2,
    )
    # Exercise an actual HF save/load boundary using a tiny, random checkpoint.
    with TemporaryDirectory() as folder:
        Qwen3ForCausalLM(config).save_pretrained(folder)
        return Qwen3ForCausalLM.from_pretrained(folder, attn_implementation="eager").train()


def convert(reference, distributed, broken=False):
    model = copy.deepcopy(reference)
    for layer in model.model.layers:
        layer.mlp = ParallelMLP(layer.mlp, distributed, broken)
    return model


def check_parameters(reference, target, gradients):
    def value(t):
        return t.grad if gradients else t

    ref = dict(reference.named_parameters())
    for key, t in target.named_parameters():
        if ".mlp." not in key:
            torch.testing.assert_close(value(t), value(ref[key]), rtol=1e-4, atol=1e-6)
    for a, b in zip(reference.model.layers, target.model.layers):
        for i, rank in enumerate(b.mlp.ranks):
            g, u = value(b.mlp.fc1[i]).chunk(2, dim=0)
            for part, weight in [(g, a.mlp.gate_proj.weight), (u, a.mlp.up_proj.weight),
                                 (value(b.mlp.fc2[i]), a.mlp.down_proj.weight)]:
                dim = 1 if weight is a.mlp.down_proj.weight else 0
                expected = value(weight).chunk(2, dim=dim)[rank]
                torch.testing.assert_close(part, expected, rtol=1e-4, atol=1e-6)


def run(distributed):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    ref = make_reference()
    ids = torch.tensor([[11, 12, 42, 2], [13, 12, 88, 2]])
    report = not distributed or dist.get_rank() == 0
    # A reversed converter can also round-trip. Test its actual forward pass.
    broken = convert(ref, distributed, broken=True)
    for a, b in zip(ref.model.layers, broken.model.layers):
        for i, rank in enumerate(b.mlp.ranks):
            up, gate = b.mlp.fc1[i].chunk(2, dim=0)
            assert torch.equal(gate, a.mlp.gate_proj.weight.chunk(2)[rank])
            assert torch.equal(up, a.mlp.up_proj.weight.chunk(2)[rank])
            assert torch.equal(b.mlp.fc2[i], a.mlp.down_proj.weight.chunk(2, 1)[rank])
    with torch.no_grad():
        observed = []
        layer = ref.model.layers[0]
        handle = layer.mlp.register_forward_pre_hook(lambda _, args: observed.append(args[0]))
        try:
            ref(input_ids=ids)
        finally:
            handle.remove()
        x = observed[0]
        error = (layer.mlp(x) - broken.model.layers[0].mlp(x)).abs().max().item()
        assert error > 1e-6
        if report:
            print(f"swapped: round_trip=OK first_mlp_max_error={error:.3e}")
    for task in ("PT", "SFT"):
        a = copy.deepcopy(ref)
        b = convert(a, distributed)
        labels = ids.clone()
        if task == "SFT":
            labels[:, :2] = -100
        expected_targets = {
            "PT": [[12, 42, 2], [12, 88, 2]],
            "SFT": [[-100, 42, 2], [-100, 88, 2]],
        }
        torch.testing.assert_close(labels[:, 1:], ids.new_tensor(expected_targets[task]))
        count = int((labels[:, 1:] != -100).sum())
        assert count == (6 if task == "PT" else 4)
        check_parameters(a, b, gradients=False)
        optimizers = [torch.optim.SGD(m.parameters(), lr=0.1) for m in (a, b)]
        for step in (1, 2):
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            expected, actual = [m(input_ids=ids, labels=labels) for m in (a, b)]
            manual = F.cross_entropy(expected.logits[:, :-1].reshape(-1, 128),
                                     labels[:, 1:].reshape(-1))
            torch.testing.assert_close(manual, expected.loss)
            torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-4, atol=1e-6)
            torch.testing.assert_close(actual.loss, expected.loss)
            expected.loss.backward()
            actual.loss.backward()
            check_parameters(a, b, gradients=True)
            for opt in optimizers:
                opt.step()
            check_parameters(a, b, gradients=False)
            if report:
                print(f"{task} step={step} targets={count} loss={actual.loss.item():.6f} "
                      "logits/grad/weights=OK")


if __name__ == "__main__":
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        if distributed and dist.get_world_size() != 2:
            raise ValueError("Use a single process or exactly two ranks")
        run(distributed)
    finally:
        if distributed:
            dist.destroy_process_group()
