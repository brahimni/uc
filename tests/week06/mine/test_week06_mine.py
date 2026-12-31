"""Week 6 mine/: composite autograd, assign corner cases, optimizers, fusion, memory planner, and gradcheck."""
from __future__ import annotations
import numpy as np
import pytest
from uc import Tensor, nn, optim, stats
from uc.nn.state import get_parameters, get_state_dict
from helpers import DEVICE, close, skip_if_shim, RefTensor

torch = pytest.importorskip("torch")
rng = np.random.default_rng(42)


def _r(*s):
  return rng.standard_normal(s).astype(np.float32)


def _check_grads(fn, *arrays, atol=1e-4, rtol=1e-3):
  ut = [Tensor(a, device=DEVICE, requires_grad=True) for a in arrays]
  fn(*ut).backward()
  R = RefTensor()
  rt = [R(a, requires_grad=True) for a in arrays]
  fn(*rt).backward()
  for u, t in zip(ut, rt):
    close(u.grad, t.grad.numpy(), atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# Composite autograd tests (pass under both UC_TORCH_SHIM=1 and uc)
# ---------------------------------------------------------------------------
def test_grad_layernorm():
  _check_grads(lambda x, w, b: (x.layernorm() * w + b).sum(), _r(3, 8), _r(8), _r(8))


def test_grad_rmsnorm():
  _check_grads(lambda x, w: (x.rmsnorm() * w).sum(), _r(3, 8), _r(8))


def test_grad_softmax_cross_entropy():
  logits = _r(4, 6)
  labels = np.array([2, 0, 5, 1], dtype=np.int32)
  u = Tensor(logits, device=DEVICE, requires_grad=True)
  u.cross_entropy(Tensor(labels, device=DEVICE)).backward()
  t = torch.tensor(logits, requires_grad=True)
  torch.nn.functional.cross_entropy(t, torch.tensor(labels).long()).backward()
  close(u.grad, t.grad.numpy(), atol=1e-5)


def test_grad_conv2d_stride2_pad1():
  x, w, b = _r(2, 2, 7, 7), _r(3, 2, 3, 3), _r(3)
  ux, uw, ub = (Tensor(a, device=DEVICE, requires_grad=True) for a in (x, w, b))
  ux.conv2d(uw, ub, stride=2, padding=1).relu().sum().backward()
  tx, tw, tb = (torch.tensor(a, requires_grad=True) for a in (x, w, b))
  torch.nn.functional.conv2d(tx, tw, tb, stride=2, padding=1).relu().sum().backward()
  close(ux.grad, tx.grad.numpy(), atol=1e-4)
  close(uw.grad, tw.grad.numpy(), atol=1e-4)
  close(ub.grad, tb.grad.numpy(), atol=1e-4)


def test_grad_max_pool2d_padded():
  x = _r(1, 2, 5, 5)
  ux = Tensor(x, device=DEVICE, requires_grad=True)
  ux.max_pool2d(3, stride=2, padding=1).sum().backward()
  tx = torch.tensor(x, requires_grad=True)
  torch.nn.functional.max_pool2d(tx, 3, stride=2, padding=1).sum().backward()
  close(ux.grad, tx.grad.numpy(), atol=1e-5)


def test_grad_avg_pool2d():
  x = _r(1, 2, 6, 6)
  ux = Tensor(x, device=DEVICE, requires_grad=True)
  ux.avg_pool2d(2).sum().backward()
  tx = torch.tensor(x, requires_grad=True)
  torch.nn.functional.avg_pool2d(tx, 2).sum().backward()
  close(ux.grad, tx.grad.numpy(), atol=1e-5)


def test_grad_sdpa_causal_gqa():
  q, k, v = _r(1, 4, 5, 4), _r(1, 2, 5, 4), _r(1, 2, 5, 4)
  _check_grads(lambda qq, kk, vv: (qq.scaled_dot_product_attention(kk, vv, is_causal=True) * 1.3).sum(), q, k, v)


def test_grad_gelu_silu():
  _check_grads(lambda x: (x.gelu() + x.silu()).sum(), _r(5, 4))


def test_grad_batchnorm2d_eval():
  x = _r(2, 3, 4, 4)
  Tensor.training = False
  bn = nn.BatchNorm2d(3)
  bn.weight = Tensor(_r(3), device=DEVICE, requires_grad=True)
  bn.bias = Tensor(_r(3), device=DEVICE, requires_grad=True)
  bn.running_mean = Tensor(_r(3), device=DEVICE)
  bn.running_var = Tensor(np.abs(_r(3)) + 0.5, device=DEVICE)
  assert "running_mean" in get_state_dict(bn) and "running_var" in get_state_dict(bn)
  assert len(get_parameters(bn)) == 2
  ux = Tensor(x, device=DEVICE, requires_grad=True)
  bn(ux).sum().backward()
  tx = torch.tensor(x, requires_grad=True)
  tw = torch.tensor(bn.weight.numpy(), requires_grad=True)
  tb = torch.tensor(bn.bias.numpy(), requires_grad=True)
  torch.nn.functional.batch_norm(
    tx, torch.tensor(bn.running_mean.numpy()), torch.tensor(bn.running_var.numpy()), tw, tb, False, 0.0, 1e-5
  ).sum().backward()
  close(ux.grad, tx.grad.numpy(), atol=1e-4)
  close(bn.weight.grad, tw.grad.numpy(), atol=1e-4)
  close(bn.bias.grad, tb.grad.numpy(), atol=1e-4)


def test_grad_cat_stack():
  _check_grads(lambda a, b: (Tensor.cat(a, b, dim=1) * 2.0).sum(), _r(2, 3), _r(2, 4))
  _check_grads(lambda a, b: (Tensor.stack([a, b], dim=0) * 1.5).sum(), _r(2, 3), _r(2, 3))


def test_grad_gather_axis1_duplicates():
  x = _r(3, 5)
  idx = np.array([1, 1, 4, 0, 4], dtype=np.int32)
  ux = Tensor(x, device=DEVICE, requires_grad=True)
  ux[:, Tensor(idx, device=DEVICE)].sum().backward()
  ref = np.zeros_like(x)
  for j in idx:
    ref[:, j] += 1.0
  close(ux.grad, ref)


# ---------------------------------------------------------------------------
# Assign & optimizer tests
# ---------------------------------------------------------------------------
def test_assign_chained_versioned():
  a = Tensor(np.array([1.0, 2.0], np.float32), device=DEVICE)
  snap1 = a * 2.0
  a.assign(Tensor(np.array([3.0, 4.0], np.float32), device=DEVICE))
  snap2 = a * 2.0
  a.assign(Tensor(np.array([5.0, 6.0], np.float32), device=DEVICE))
  close(snap1, [2.0, 4.0])
  close(snap2, [6.0, 8.0])
  close(a, [5.0, 6.0])


def test_assign_preserves_requires_grad_and_tying():
  w = Tensor(_r(4, 3), device=DEVICE, requires_grad=True)
  w_alias = w
  w.assign(Tensor(np.ones((4, 3), np.float32), device=DEVICE))
  assert w.requires_grad and w_alias is w
  close(w_alias, np.ones((4, 3), np.float32))


def test_adamw_matches_torch():
  w0 = _r(4, 5)
  u = Tensor(w0.copy(), device=DEVICE, requires_grad=True)
  t = torch.tensor(w0.copy(), requires_grad=True)
  uopt = optim.AdamW([u], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
  topt = torch.optim.AdamW([t], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
  for s in range(5):
    x = _r(3, 5)
    uopt.zero_grad(); ((u @ Tensor(x, device=DEVICE).T) ** 2).sum().backward(); uopt.step()
    topt.zero_grad(); ((t @ torch.tensor(x).T) ** 2).sum().backward(); topt.step()
    close(u, t.detach().numpy(), atol=1e-5, rtol=1e-4)


def test_sgd_momentum_wd_matches_torch():
  w0 = _r(4, 4)
  u = Tensor(w0.copy(), device=DEVICE, requires_grad=True)
  t = torch.tensor(w0.copy(), requires_grad=True)
  uopt = optim.SGD([u], lr=0.05, momentum=0.9, weight_decay=0.05)
  topt = torch.optim.SGD([t], lr=0.05, momentum=0.9, weight_decay=0.05)
  for _ in range(4):
    uopt.zero_grad(); (u * u).sum().backward(); uopt.step()
    topt.zero_grad(); (t * t).sum().backward(); topt.step()
    close(u, t.detach().numpy(), atol=1e-5)


# ---------------------------------------------------------------------------
# Fusion & Stage 2 Memory Planner checks (uc compiler only)
# ---------------------------------------------------------------------------
@skip_if_shim
def test_fusion_conv_bias_relu_one_kernel():
  x, w, b = _r(1, 3, 8, 8), _r(4, 3, 3, 3), _r(4)
  tx, tw, tb = Tensor(x).realize(), Tensor(w).realize(), Tensor(b).realize()
  stats.reset()
  tx.conv2d(tw, tb, padding=1).relu().realize()
  assert stats.kernels == 1


@skip_if_shim
def test_fusion_layernorm_kernels():
  x = Tensor(_r(8, 32)).realize()
  stats.reset()
  x.layernorm().realize()
  assert stats.kernels <= 3


@skip_if_shim
def test_memplan_matches_no_memplan(monkeypatch):
  x_arr = _r(4, 16)

  def run_mlp():
    Tensor.manual_seed(7)
    m = nn.Linear(16, 12)
    m2 = nn.Linear(12, 6)
    x = Tensor(x_arr)
    y = m2(m(x).relu()).softmax()
    loss = y.sum()
    loss.backward()
    return y.numpy(), m.weight.grad.numpy(), m2.weight.grad.numpy()

  monkeypatch.setenv("UC_NO_MEMPLAN", "1")
  a = run_mlp()
  monkeypatch.delenv("UC_NO_MEMPLAN", raising=False)
  b = run_mlp()
  for x, y in zip(a, b):
    assert np.array_equal(x, y)


# ---------------------------------------------------------------------------
# Central-difference numerical gradcheck
# ---------------------------------------------------------------------------
def _gradcheck(fn, x0: np.ndarray, eps: float = 1e-3, atol: float = 2e-3):
  ux = Tensor(x0.astype(np.float32), device=DEVICE, requires_grad=True)
  fn(ux).backward()
  got = ux.grad.numpy().astype(np.float64)
  num = np.zeros_like(got)
  for idx in np.ndindex(x0.shape):
    xp = x0.copy(); xp[idx] += eps
    xm = x0.copy(); xm[idx] -= eps
    fp = float(fn(Tensor(xp.astype(np.float32), device=DEVICE)).item())
    fm = float(fn(Tensor(xm.astype(np.float32), device=DEVICE)).item())
    num[idx] = (fp - fm) / (2.0 * eps)
  np.testing.assert_allclose(got, num, atol=atol, rtol=1e-2)


def test_gradcheck_detach_and_pad_shrink():
  x = np.array([1.0, -2.0, 3.0, 4.0], np.float64)
  # detach() stops gradient through the first factor, so d/dt (t.detach() * t + 2*t) == t + 2
  ux = Tensor(x.astype(np.float32), device=DEVICE, requires_grad=True)
  (ux.detach() * ux + ux * 2.0).sum().backward()
  close(ux.grad, x + 2.0, atol=1e-5)
  # pad/shrink and non-trivial expression match finite differences
  _gradcheck(lambda t: (t.pad(((1, 1),)).shrink(((1, 4),)) ** 2).sum(), x)
  _gradcheck(lambda t: (t.gelu() * t.sigmoid()).sum(), x)
