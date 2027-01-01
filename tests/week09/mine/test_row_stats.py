"""uc.opt_gpu RowStatsPlan: a softmax's row max and sum of exponentials in one pass (online softmax), as the GPU
scheduler fuses them for log_softmax and cross-entropy over half logits."""
import numpy as np
import pytest
from uc import Tensor, dtypes
from helpers import needs_cuda, skip_if_shim

pytestmark = [skip_if_shim]
rng = np.random.default_rng(21)


def _kinds(monkeypatch):
  import uc.runtime.cuda as rt
  kinds, orig = [], rt.optimize_kernel_gpu
  def spy(k, *a, **kw):
    prog = orig(k, *a, **kw)
    kinds.append(prog.kind)
    return prog
  monkeypatch.setattr(rt, "optimize_kernel_gpu", spy)
  return kinds


def _bf16(x: np.ndarray) -> np.ndarray:
  """x rounded to bf16 (to nearest even), as float32."""
  u = x.astype(np.float32).view(np.uint32)
  return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def _ce(logits: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray]:
  x = logits.astype(np.float64)
  m = x.max(-1, keepdims=True)
  lse = m + np.log(np.exp(x - m).sum(-1, keepdims=True))
  loss = float((lse[:, 0] - x[np.arange(len(x)), labels]).mean())
  g = np.exp(x - lse)
  g[np.arange(len(x)), labels] -= 1
  return loss, g / len(x)


@needs_cuda
@pytest.mark.parametrize("fused", ["1", "0"])
@pytest.mark.parametrize("scale", [1.0, 300.0])
def test_cross_entropy(monkeypatch, fused, scale):
  """Loss and logits gradient match float64; with UC_ROW_STATS=1 one row_stats kernel replaces the max and sum
  row kernels.  scale 300 spreads each row over +-1000: the running max grows often and the rescale matters."""
  monkeypatch.setenv("UC_CACHE_DIR", "")
  monkeypatch.setenv("UC_ROW_STATS", fused)
  kinds = _kinds(monkeypatch)
  N, C = 96, 2056
  x = _bf16(rng.standard_normal((N, C)).astype(np.float32) * scale)
  x[:, :8] = x[:, :8] - 4 * scale                     # the first block of each row is not its max
  y = rng.integers(0, C, N).astype(np.int32)
  lg = Tensor(x, device="CUDA").cast(dtypes.bf16).realize()
  lg.requires_grad = True
  loss = lg.cast(dtypes.f32).cross_entropy(Tensor(y, device="CUDA"))
  loss.backward()
  want_loss, want_g = _ce(x, y)
  np.testing.assert_allclose(loss.numpy(), want_loss, rtol=1e-5)
  g = lg.grad.cast(dtypes.f32).numpy()
  np.testing.assert_allclose(g, want_g, rtol=1e-2, atol=1e-2 * np.abs(want_g).max())     # the gradient is bf16
  assert ("row_stats" in kinds) == (fused == "1")


@needs_cuda
def test_log_softmax_matches_unfused(monkeypatch):
  """The fused statistics give log_softmax within a few f32 ulps of the two-pass kernels."""
  monkeypatch.setenv("UC_CACHE_DIR", "")
  x = rng.standard_normal((64, 50304 // 8)).astype(np.float32) * 8
  out = {}
  for fused in ("1", "0"):
    monkeypatch.setenv("UC_ROW_STATS", fused)
    t = Tensor(x, device="CUDA").cast(dtypes.bf16).realize()
    out[fused] = t.cast(dtypes.f32).log_softmax(-1).numpy()
  np.testing.assert_allclose(out["1"], out["0"], rtol=0, atol=4e-6 * np.abs(out["0"]).max())


@needs_cuda
def test_not_fused_for_odd_rows(monkeypatch):
  """C not a multiple of 8: no 16-byte loads, the two row kernels stay."""
  monkeypatch.setenv("UC_CACHE_DIR", "")
  monkeypatch.setenv("UC_ROW_STATS", "1")
  kinds = _kinds(monkeypatch)
  x = rng.standard_normal((32, 1001)).astype(np.float32)
  t = Tensor(x, device="CUDA").cast(dtypes.bf16).realize()
  got = t.cast(dtypes.f32).log_softmax(-1).numpy()
  xb = _bf16(x).astype(np.float64)
  want = xb - xb.max(-1, keepdims=True)
  want -= np.log(np.exp(want).sum(-1, keepdims=True))
  np.testing.assert_allclose(got, want, rtol=0, atol=1e-5)
  assert "row_stats" not in kinds


@needs_cuda
@pytest.mark.parametrize("width", [4096, 50304])
@pytest.mark.parametrize("fuse", [False, True])
def test_vocab_projection_loss(monkeypatch, width, fuse):
  """The head's two GEMM gradients include the upstream loss scaling."""
  monkeypatch.setenv("UC_CACHE_DIR", "")
  monkeypatch.setenv("UC_VOCAB_CE", "1")
  monkeypatch.setenv("UC_VOCAB_FUSE", str(int(fuse)))
  kinds = _kinds(monkeypatch)
  gen = np.random.default_rng(3)
  x = _bf16(gen.normal(size=(64, 256)).astype(np.float32))
  w = _bf16(gen.normal(size=(width, 256)).astype(np.float32) * .1)
  labels = gen.integers(0, width, 64, dtype=np.int32)
  labels[:2] = [0, width - 1]
  a, b = [Tensor(v, device="CUDA").cast(dtypes.bf16).realize() for v in (x,w)]
  a.requires_grad = b.requires_grad = True
  logits = (a @ b.transpose()).cast(dtypes.f32)
  loss = logits.cross_entropy(Tensor(labels, device="CUDA")) / 2
  loss.backward()
  assert ("row_stats+grad" in kinds) == fuse
  expected, grad = _ce(logits.numpy(), labels)
  np.testing.assert_allclose(loss.item(), expected / 2, rtol=2e-5)
  grad = _bf16(grad / 2)
  for got, want in [(a.grad, grad @ w), (b.grad, grad.T @ x)]:
    np.testing.assert_allclose(got.cast(dtypes.f32).numpy(), want, rtol=.015, atol=.002*np.abs(want).max())
