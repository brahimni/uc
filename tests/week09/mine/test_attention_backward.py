"""Fused attention backward (FlashAttention-2): gradients of the tensor-core attention kernel against PyTorch."""
import numpy as np
import pytest
from uc import Tensor, dtypes, stats
from helpers import needs_cuda, skip_if_shim

pytestmark = [needs_cuda]
torch = pytest.importorskip("torch")


def _run(B, H, Hk, T, D, causal, seed=0):
  g = torch.Generator(device="cuda").manual_seed(seed)
  q, k, v = (torch.randn(B, h, T, D, device="cuda", generator=g).bfloat16() for h in (H, Hk, Hk))
  w = torch.randn(B, H, T, D, device="cuda", generator=g)           # loss = sum(out * w): dO = w (rounded to bf16)
  # reference: f32 math on the same bf16 inputs
  qr, kr, vr = (x.float().requires_grad_(True) for x in (q, k, v))
  rep = lambda x: x.repeat_interleave(H // Hk, dim=1)
  out = torch.nn.functional.scaled_dot_product_attention(qr, rep(kr), rep(vr), is_causal=causal)
  (out * w.bfloat16().float()).sum().backward()

  uq, uk, uv = (Tensor(x.float().cpu().numpy(), device="CUDA").cast(dtypes.bf16).realize() for x in (q, k, v))
  for t in (uq, uk, uv): t.requires_grad = True
  uw = Tensor(w.cpu().numpy(), device="CUDA").cast(dtypes.bf16).realize()
  o = uq.scaled_dot_product_attention(uk, uv, is_causal=causal)
  assert any(n.op.name == "ATTENTION" for n in o._uop.toposort()), "training should use the fused kernel"
  (o * uw).cast(dtypes.f32).sum().backward()
  for name, ut, rt in (("dq", uq, qr), ("dk", uk, kr), ("dv", uv, vr)):
    got, ref = ut.grad.cast(dtypes.f32).numpy(), rt.grad.cpu().numpy()
    scale = np.abs(ref).max() + 1e-6
    err = np.abs(got - ref).max() / scale
    assert err < 3e-2, f"{name}: max error {err:.3g} of max |grad| {scale:.3g}"


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("T", [64, 100, 256, 1024])
def test_attention_backward_matches_torch(T, causal):
  _run(2, 4, 4, T, 64, causal)


@pytest.mark.parametrize("D", [32, 48])
def test_attention_backward_narrow_heads(D):
  _run(1, 2, 2, 130, D, True)


def test_attention_backward_grouped_query():
  _run(2, 8, 2, 192, 64, True)


@skip_if_shim
def test_attention_backward_kernel_count():
  q = Tensor(np.random.default_rng(0).standard_normal((1, 4, 512, 64), np.float32), device="CUDA").cast(dtypes.bf16).realize()
  q.requires_grad = True
  o = q.scaled_dot_product_attention(q, q, is_causal=True)
  loss = o.cast(dtypes.f32).sum()
  stats.reset()
  loss.backward()
  # forward, lse, delta, dq, dkv, then the sums of the three gradients of the shared q: no T x T intermediates
  assert stats.kernels <= 10, stats.kernels


@skip_if_shim
@pytest.mark.parametrize("fused", ["1", "0"])
def test_attention_backward_fused_dq(monkeypatch, fused):
  """UC_ATTN_FUSED_BWD=1 (default): dq comes out of the dkv kernel (atomics into f32), not a kernel of its own."""
  from uc.runtime import cuda
  monkeypatch.setattr(cuda, "optimize_kernel_gpu", _record(cuda.optimize_kernel_gpu, kinds := []))
  monkeypatch.setenv("UC_ATTN_FUSED_BWD", fused)
  _run(2, 4, 4, 256, 64, True, seed=3)
  assert ("attention dqkv" in kinds) == (fused == "1"), kinds
  assert ("attention dq" in kinds) == (fused == "0"), kinds


def _record(fn, kinds):
  def wrapped(*a, **kw):
    prog = fn(*a, **kw)
    kinds.append(prog.kind)
    return prog
  return wrapped


def _sm90():
  from uc.runtime import cuda
  try:
    return cuda.device("CUDA").arch >= 90
  except Exception:
    return False


def _uc_grads(q, k, v, w, causal):
  uq, uk, uv = (Tensor(x, device="CUDA").cast(dtypes.bf16).realize() for x in (q, k, v))
  for t in (uq, uk, uv): t.requires_grad = True
  uw = Tensor(w, device="CUDA").cast(dtypes.bf16).realize()
  (uq.scaled_dot_product_attention(uk, uv, is_causal=causal) * uw).cast(dtypes.f32).sum().backward()
  return [t.grad.cast(dtypes.f32).numpy() for t in (uq, uk, uv)]


@skip_if_shim
@pytest.mark.skipif(not _sm90(), reason="needs an sm_90 GPU (wgmma has no emulator)")
@pytest.mark.parametrize("keys", [64, 128])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("B,H,Hk,T", [(2, 4, 4, 64), (2, 4, 4, 256), (1, 12, 12, 1024), (2, 8, 2, 192)])
def test_wgmma_backward_matches_mma(monkeypatch, causal, B, H, Hk, T, keys):
  """UC_ATTN_WGMMA_BWD=1 on sm_90: the fused backward runs on wgmma, with the same algorithm and roundings as the
  mma.sync kernel, so the gradients agree to f32 summation order.  keys = 64: one warpgroup a block
  (renderer_cuda._attention_wgmma_dkv); 128: two, summing their dq partials in shared memory (_attention_wgmma_dkv2,
  when the keys divide into 128s)."""
  import uc.opt_gpu as opt_gpu
  from uc.runtime import cuda
  monkeypatch.setattr(opt_gpu, "ATTN_WGMMA_BWD", True)
  monkeypatch.setattr(opt_gpu, "ATTN_WGMMA_BWD2", keys == 128)
  rng = np.random.default_rng(T + causal)
  q = rng.standard_normal((B, H, T, 64)).astype(np.float32)
  k, v = (rng.standard_normal((B, Hk, T, 64)).astype(np.float32) for _ in range(2))
  w = rng.standard_normal((B, H, T, 64)).astype(np.float32)
  srcs, orig = [], cuda.render_launch
  monkeypatch.setattr(cuda, "render_launch", lambda l: (srcs.append(orig(l)), srcs[-1])[1])
  monkeypatch.setenv("UC_CACHE_DIR", "")
  got = _uc_grads(q, k, v, w, causal)
  # grouped-query attention sums dK/dV over each group and computes dq apart (no fused dq): mma.sync there
  assert any("uc_stmatrix4(sb" in s for s in srcs) == (H == Hk), "the wgmma backward runs for the fused dq"
  two = any("bar.arrive 1, 256" in s for s in srcs)
  assert two == (H == Hk and keys == 128 and T % 128 == 0), "two warpgroups for 128-key blocks"
  monkeypatch.setattr(opt_gpu, "ATTN_WGMMA", False)
  ref = _uc_grads(q + 0.0, k, v, w, causal)
  for name, a, b in zip(("dq", "dk", "dv"), got, ref):
    err = np.abs(a - b).max() / (np.abs(b).max() + 1e-6)
    assert err < 1e-2, f"{name}: max difference {err:.3g} of max |grad|"


def _dq_bulk_grads(monkeypatch, bulk, q, k, v, w, causal, force_arch=None, keys=64):
  """Gradients with the sm_90 bulk dq reduce on or off; the sources of the fused backward kernels."""
  import uc.opt_gpu as opt_gpu
  from uc.runtime import cuda
  monkeypatch.setattr(opt_gpu, "ATTN_DQ_BULK", bulk)
  monkeypatch.setattr(opt_gpu, "ATTN_WGMMA_BWD", False)
  monkeypatch.setenv("UC_CACHE_DIR", "")
  monkeypatch.setenv("UC_ATTN_BWD_TQ", str(keys))     # 64 keys a block: a 16-query slab per warp; 128: two warps a slab
  if force_arch is not None:                          # the emulator: plan attention as on sm_90 (mma.sync path only)
    monkeypatch.setattr(opt_gpu, "ATTN_WGMMA", False)
    orig_opt = cuda.optimize_kernel_gpu
    monkeypatch.setattr(cuda, "optimize_kernel_gpu", lambda kn, a, s: orig_opt(
      kn, force_arch if isinstance(kn.plan, opt_gpu.AttentionPlan) else a, s))
  srcs, orig = [], cuda.render_launch
  monkeypatch.setattr(cuda, "render_launch", lambda l: (srcs.append(orig(l)), srcs[-1])[1])
  return _uc_grads(q, k, v, w, causal), srcs


def _dq_bulk_inputs(B, H, T, seed):
  rng = np.random.default_rng(seed)
  return [rng.standard_normal((B, H, T, 64)).astype(np.float32) for _ in range(4)]


@skip_if_shim
@pytest.mark.skipif("os.environ.get('UC_CUDA_EMU') != '1'", reason="forces sm_90 plans: the emulator only")
@pytest.mark.parametrize("keys", [64, 128])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("B,H,T", [(1, 2, 128), (2, 3, 256)])
def test_dq_bulk_layout_emulated(monkeypatch, causal, B, H, T, keys):
  """The sm_90 bulk dq path lays dq_acc out in mma accumulator order (opt_gpu.attention_dq_bulk_index).  The
  emulator has no bulk copies, so it adds the same fragment-ordered slab with atomics: this checks the layout and
  the dq store's index against the row-major path.  dk and dv agree exactly; dq gets the same f32 addends, in an
  order that the emulator's threads decide (a misplaced element would be off by its whole value)."""
  q, k, v, w = _dq_bulk_inputs(B, H, T, T + causal)
  ref, _ = _dq_bulk_grads(monkeypatch, False, q, k, v, w, causal, force_arch=90, keys=keys)
  got, srcs = _dq_bulk_grads(monkeypatch, True, q + 0.0, k, v, w, causal, force_arch=90, keys=keys)
  assert any("cp.reduce.async.bulk" in s for s in srcs), "the bulk dq path should be chosen"
  np.testing.assert_array_equal(got[1], ref[1], err_msg="dk")
  np.testing.assert_array_equal(got[2], ref[2], err_msg="dv")
  err = np.abs(got[0] - ref[0]).max() / (np.abs(ref[0]).max() + 1e-6)
  assert err < 1e-2, f"dq: max difference {err:.3g} of max |grad|"


@skip_if_shim
@pytest.mark.skipif(not _sm90(), reason="needs an sm_90 GPU (cp.reduce.async.bulk)")
@pytest.mark.parametrize("keys", [64, 128])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("B,H,T", [(2, 4, 64), (2, 4, 256), (1, 12, 1024), (2, 3, 192)])
def test_dq_bulk_matches_atomics(monkeypatch, causal, B, H, T, keys):
  """On sm_90 each warp adds its 16 x 64 dq slab with one bulk reduce per key block instead of 2048 red.global.v2
  per block: the same f32 addends in another order, so dq agrees to summation order and dk/dv exactly."""
  q, k, v, w = _dq_bulk_inputs(B, H, T, T + causal)
  ref, _ = _dq_bulk_grads(monkeypatch, False, q, k, v, w, causal, keys=keys)
  got, srcs = _dq_bulk_grads(monkeypatch, True, q + 0.0, k, v, w, causal, keys=keys)
  assert any("cp.reduce.async.bulk" in s for s in srcs), "the bulk dq path should be chosen"
  for name, a, b in zip(("dq", "dk", "dv"), got, ref):
    err = np.abs(a - b).max() / (np.abs(b).max() + 1e-6)
    assert err < (1e-2 if name == "dq" else 1e-6), f"{name}: max difference {err:.3g} of max |grad|"


def _rows_grads(monkeypatch, rows, q, k, v, w, causal, force_arch=None, keys=64):
  import uc.opt_gpu as opt_gpu
  monkeypatch.setattr(opt_gpu, "ATTN_BWD_ROWS", rows)
  return _dq_bulk_grads(monkeypatch, True, q, k, v, w, causal, force_arch=force_arch, keys=keys)


_ROWS_COPY = "[TQ keys][D + E] over the loop's tiles"     # the staged dkv epilogue (the ws forward also bulk-copies)


@skip_if_shim
@pytest.mark.skipif("os.environ.get('UC_CUDA_EMU') != '1'", reason="forces sm_90 plans: the emulator only")
@pytest.mark.parametrize("keys", [64, 128])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("B,H,T", [(1, 2, 128), (2, 3, 256)])
def test_dkv_rows_emulated(monkeypatch, causal, B, H, T, keys):
  """The sm_90 dkv kernel stages its block's [dK | dV] rows in shared memory and writes them with one bulk copy
  (AttentionPlan.rows_out; the emulator copies them with a loop): the same bf16 values at the same places."""
  q, k, v, w = _dq_bulk_inputs(B, H, T, T + causal)
  ref, srcs0 = _rows_grads(monkeypatch, False, q, k, v, w, causal, force_arch=90, keys=keys)
  assert not any(_ROWS_COPY in s for s in srcs0)       # before the next run's hook also appends here
  got, srcs = _rows_grads(monkeypatch, True, q + 0.0, k, v, w, causal, force_arch=90, keys=keys)
  assert any(_ROWS_COPY in s for s in srcs)
  np.testing.assert_array_equal(got[1], ref[1], err_msg="dk")
  np.testing.assert_array_equal(got[2], ref[2], err_msg="dv")
  err = np.abs(got[0] - ref[0]).max() / (np.abs(ref[0]).max() + 1e-6)
  assert err < 1e-2, f"dq: max difference {err:.3g} of max |grad|"


@skip_if_shim
@pytest.mark.skipif(not _sm90(), reason="needs an sm_90 GPU (cp.async.bulk)")
@pytest.mark.parametrize("keys", [64, 128])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("B,H,T", [(2, 4, 64), (2, 4, 256), (1, 12, 1024), (2, 3, 192)])
def test_dkv_rows_matches_stores(monkeypatch, causal, B, H, T, keys):
  """The staged [dK | dV] rows and one bulk copy per block: dk and dv exactly the per-element stores' values (dq's
  addends arrive in another order)."""
  q, k, v, w = _dq_bulk_inputs(B, H, T, T + causal)
  ref, srcs0 = _rows_grads(monkeypatch, False, q, k, v, w, causal, keys=keys)
  assert not any(_ROWS_COPY in s for s in srcs0)       # before the next run's hook also appends here
  got, srcs = _rows_grads(monkeypatch, True, q + 0.0, k, v, w, causal, keys=keys)
  assert any(_ROWS_COPY in s for s in srcs)
  np.testing.assert_array_equal(got[1], ref[1], err_msg="dk")
  np.testing.assert_array_equal(got[2], ref[2], err_msg="dv")
  err = np.abs(got[0] - ref[0]).max() / (np.abs(ref[0]).max() + 1e-6)
  assert err < 1e-2, f"dq: max difference {err:.3g} of max |grad|"


@skip_if_shim
@pytest.mark.skipif(not _sm90(), reason="Hopper fused backward")
def test_deterministic_attention(monkeypatch):
  from uc.runtime import cuda
  monkeypatch.setenv("UC_DETERMINISTIC", "1")
  monkeypatch.setenv("UC_ATTN_FUSED_BWD", "1")
  srcs, orig = [], cuda.render_launch
  monkeypatch.setattr(cuda, "render_launch", lambda l: (srcs.append(orig(l)), srcs[-1])[1])
  args = _dq_bulk_inputs(1, 12, 1024, 1337)
  ref = _uc_grads(*args, True)
  for _ in range(3):
    for a, b in zip(ref, _uc_grads(*args, True)):
      assert np.isfinite(a).all() and a.tobytes() == b.tobytes()
  assert not any("cp.reduce.async.bulk" in s for s in srcs)


@skip_if_shim
@pytest.mark.skipif(not _sm90(), reason="Hopper warp-specialized backward")
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("length", [128, 256, 1024])
def test_ws_backward(monkeypatch, length, causal):
  from uc.runtime import cuda
  args = _dq_bulk_inputs(1, 4, length, 31)
  monkeypatch.setenv("UC_CACHE_DIR", "")
  monkeypatch.setenv("UC_ATTN_WS_BWD", "0")
  ref = _uc_grads(*args, causal)
  monkeypatch.setenv("UC_ATTN_WS_BWD", "1")
  srcs, orig = [], cuda.render_launch
  monkeypatch.setattr(cuda, "render_launch", lambda l: (srcs.append(orig(l)), srcs[-1])[1])
  got = _uc_grads(*args, causal)
  assert any("bar.arrive %0, 384" in s for s in srcs)
  for a, b in zip(got, ref):
    assert np.max(np.abs(a-b)) <= .01 * np.max(np.abs(b)) + 1e-6
