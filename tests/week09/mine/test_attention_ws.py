"""renderer_cuda._attention_ws: the warp-specialized Hopper forward -- a TMA producer warpgroup and two consumer
warpgroups sharing K and V tiles (FlashAttention-3's structure).  Each query row's arithmetic is _attention_wgmma's,
so the two kernels agree bit for bit.  Needs an sm_90 GPU (TMA and wgmma have no emulator)."""
import numpy as np
import pytest
from uc import Tensor, dtypes
from uc.uop import Ops, UOp
import uc.opt_gpu as opt_gpu
from helpers import needs_cuda, skip_if_shim
from test_attention_pipeline import _reference, f32, needs_sm90

def gpu(f):
  return skip_if_shim(needs_cuda(needs_sm90(f)))


def _qkv(dtype, B, H, T, packed):
  """q, k, v on the GPU and their values: packed = GPT-2's layout, heads side by side in rows of a (B, T, 3, H, 64)
  buffer (a 4-d TMA map over d, h, t, b); else three contiguous (B, H, T, 64) buffers (3-d: d, t, vg)."""
  x = Tensor(f32(B, T, 3, H, 64) if packed else f32(3, B, H, T, 64)).cast(dtype).cast(dtypes.f32).numpy()
  buf = Tensor(np.ascontiguousarray(x), device="CUDA").cast(dtype).realize()
  if packed:
    return [buf[:, :, i].permute(0, 2, 1, 3) for i in range(3)], [x[:, :, i].transpose(0, 2, 1, 3) for i in range(3)]
  return [buf[i] for i in range(3)], [x[i] for i in range(3)]


def _fwdlse(q, k, v, causal):
  return Tensor._from_uop(UOp(Ops.ATTENTION, dtypes.f32, (q._uop, k._uop, v._uop), (causal, "fwdlse")),
                          (q, k, v), q._device).numpy()


@gpu
@pytest.mark.parametrize("dtype", [dtypes.bf16, dtypes.f16])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("T,packed", [(128, False), (256, True), (512, False), (1024, True)])
@pytest.mark.parametrize("kt", [128, 64])
@pytest.mark.parametrize("overlap,rows", [(True, True), (False, True), (True, False)])
def test_ws_forward_matches_wgmma(monkeypatch, dtype, causal, T, packed, kt, overlap, rows):
  """Both loops (overlap: FlashAttention-3's intra-warpgroup overlap), both epilogues (rows: staged rows and one
  bulk copy per warpgroup), both TMA map forms, whole and partial key tiles per block: bit for bit the cp.async
  wgmma kernel's [O | L]."""
  import uc.runtime.cuda as rt
  monkeypatch.setenv("UC_CACHE_DIR", "")
  monkeypatch.setattr(opt_gpu, "ATTN_WS_OVERLAP", overlap)
  monkeypatch.setattr(opt_gpu, "ATTN_WS_ROWS", rows)
  monkeypatch.setattr(opt_gpu, "ATTN_WS_KT", kt)
  monkeypatch.setattr(opt_gpu, "ATTN_WGMMA_KT", kt)
  monkeypatch.setattr(opt_gpu, "ATTN_WGMMA_TQ", 64)
  plans, orig = [], rt.render_launch
  monkeypatch.setattr(rt, "render_launch", lambda l: (plans.append((l.kernel.plan, l.tmaps)), orig(l))[1])
  (q, k, v), (qn, kn, vn) = _qkv(dtype, 2, 3, T, packed)
  ws = _fwdlse(q, k, v, causal)
  (p, maps), = [(p, m) for p, m in plans if isinstance(p, opt_gpu.AttentionPlan)]
  assert p.ws and p.TQ == 128 and p.overlap == overlap and (p.rows_out == (0, T * 65) if rows else p.rows_out is None)
  assert len(maps) == 3 and all(len(m.dims) == (4 if packed else 3) for m in maps)
  assert np.abs(ws[..., :64] - _reference(qn, kn, vn, causal)).max() < 2e-2
  monkeypatch.setattr(opt_gpu, "ATTN_WS", False)
  q2 = (q.cast(dtypes.f32) + 0.0).cast(dtype).realize()                  # a fresh graph: no cached kernel
  plans.clear()
  ref = _fwdlse(q2, k, v, causal)
  assert not any(getattr(p, "ws", False) for p, _ in plans)
  np.testing.assert_array_equal(ws, ref)                                  # O and L, bit for bit


@gpu
def test_ws_falls_back_for_partial_query_blocks(monkeypatch):
  """T = 192 is not a whole number of 128-query blocks: the cp.async wgmma kernel runs (and is exact)."""
  import uc.runtime.cuda as rt
  monkeypatch.setenv("UC_CACHE_DIR", "")
  plans, orig = [], rt.render_launch
  monkeypatch.setattr(rt, "render_launch", lambda l: (plans.append(l.kernel.plan), orig(l))[1])
  (q, k, v), (qn, kn, vn) = _qkv(dtypes.bf16, 1, 2, 192, True)
  got = q.scaled_dot_product_attention(k, v, is_causal=True).cast(dtypes.f32).numpy()
  assert not any(getattr(p, "ws", False) for p in plans)
  assert np.abs(got - _reference(qn, kn, vn, True)).max() < 2e-2



def test_rows_out_needs_contiguous_aligned_rows():
  """rows_out only for fwdlse [O | L] rows of E + 1 floats, one after another, 16-byte aligned (c0, cg, buffer)."""
  from uc.ir import BufferAlloc, ExecScope
  vg, vt, ve = (UOp(Ops.RANGE, dtypes.i32, (), (n, i, ExecScope.SERIAL)) for i, n in enumerate((6, 128, 64)))
  acc = UOp(Ops.ACC, dtypes.f32, (), 0)
  c = lambda n: UOp.const(dtypes.i32, n)
  add = lambda *xs: xs[0] if len(xs) == 1 else UOp(Ops.ADD, dtypes.i32, (xs[0], add(*xs[1:])))
  mul = lambda x, n: UOp(Ops.MUL, dtypes.i32, (x, c(n)))
  class P:                                                     # the fields _attention_rows_out reads
    def __init__(self, idx, idx2, mode="fwdlse", byte_offset=0):
      alloc = BufferAlloc(id=7, size=6 * 128 * 65 + 64, dtype=dtypes.f32, device="CUDA:0", byte_offset=byte_offset)
      self.__dict__.update(mode=mode, alloc=alloc, val=acc, acc=acc, idx=idx, idx2=idx2, vg=vg, vt=vt, ve=ve, E=64)
  row = lambda c0, cg: (add(mul(vg, cg), mul(vt, 65), ve, c(c0)), add(mul(vg, cg), mul(vt, 65), c(c0 + 64)))
  rows_out = opt_gpu._attention_rows_out
  assert rows_out(P(*row(0, 128 * 65))) == (0, 128 * 65)
  assert rows_out(P(*row(8, 128 * 65 + 4))) == (8, 128 * 65 + 4)
  assert rows_out(P(*row(2, 128 * 65))) is None                # rows start 8-byte aligned
  assert rows_out(P(*row(0, 128 * 65 + 2))) is None            # heads do
  assert rows_out(P(*row(0, 128 * 65), byte_offset=8)) is None  # the buffer does
  assert rows_out(P(add(mul(vg, 8192), mul(vt, 64), ve), add(mul(vg, 128), vt, c(6 * 8192)))) is None   # L in a block of its own
  assert rows_out(P(*row(0, 128 * 65), mode="fwd")) is None
