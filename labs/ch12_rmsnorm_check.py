import torch

base = torch.arange(1, 25, dtype=torch.float64).view(4, 6)
eps = 1e-6
dy_uniform = torch.full((4, 3), 0.5, dtype=torch.float64)
dy_distinct = torch.tensor(
    [[1, 2, 3], [-4, -5, -6], [7, 8, 9], [10, 11, 12]],
    dtype=torch.float64,
)

def run(op, dy):
    x = base.clone()[:, ::2].requires_grad_()
    assert x.shape == (4, 3) and x.stride() == (6, 2)
    weight = torch.ones(3, dtype=x.dtype, requires_grad=True)
    y = op(x, weight)
    dx, dw = torch.autograd.grad(y, (x, weight), grad_outputs=dy)
    return y, dx, dw

def reference(x, w):
    return x * w / torch.sqrt(x.square().mean(-1, keepdim=True) + eps)

def candidate(x, w):
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), w, eps)

for dy in (dy_uniform, dy_distinct):
    for expected, actual in zip(run(reference, dy), run(candidate, dy)):
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

def swapped_backward(x, w):
    y = candidate(x, w)
    y.register_hook(lambda grad: grad[[1, 0, 2, 3]])
    return y

for expected, actual in zip(run(reference, dy_uniform), run(swapped_backward, dy_uniform)):
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
print("dy_uniform: 前两行相同，错接仍通过检查")

expected_y, expected_dx, expected_dw = run(reference, dy_distinct)
actual_y, actual_dx, actual_dw = run(swapped_backward, dy_distinct)
torch.testing.assert_close(actual_y, expected_y, atol=1e-12, rtol=1e-12)
bad_dx = ~torch.isclose(actual_dx, expected_dx, atol=1e-12, rtol=1e-12)
bad_dw = ~torch.isclose(actual_dw, expected_dw, atol=1e-12, rtol=1e-12)
assert bad_dx.any() or bad_dw.any(), "测试未识别故意引入的反向错误"
print("dy_distinct: 前向一致，梯度检查发现错接")
if bad_dx.any():
    row, col = bad_dx.nonzero()[0].tolist()
    print("dX mismatch", (row, col), expected_dx[row, col].item(),
          actual_dx[row, col].item())
if bad_dw.any():
    col = bad_dw.nonzero()[0].item()
    print("dγ mismatch", col, expected_dw[col].item(), actual_dw[col].item())
