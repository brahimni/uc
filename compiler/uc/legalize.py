"""Week 9: half precision, Stage 1 -> Stage 1.  bf16 and f16 are storage formats: all arithmetic runs in f32.

  op(a, b) on halves    ->  cast(half, op_f32(cast(f32, a), cast(f32, b)))      each op rounds once, like PyTorch
  reduce(x) on halves   ->  cast(half, reduce_f32(cast(f32, x)))                accumulate in f32, round at the end
  reduce(a * b)         ->  cast(half, reduce_f32(f32(a) * f32(b)))             products stay exact, like a tensor core

So backends only see halves in loads, stores, selects (WHERE copies bits) and casts.
"""
from __future__ import annotations
from uc.dtype import dtypes
from uc.uop import ALU1_OPS, ALU2_OPS, CMP_OPS, Ops, UOp

HALVES = (dtypes.bf16, dtypes.f16)
_ALU = ALU1_OPS | ALU2_OPS


def _f32(u: UOp) -> UOp:
  return UOp(Ops.CAST, dtypes.f32, (u,)) if u.dtype in HALVES else u


_MOVE = (Ops.RESHAPE, Ops.PERMUTE, Ops.EXPAND, Ops.SHRINK, Ops.PAD, Ops.FLIP)


def _wide(n: UOp, wide: dict[UOp, UOp]) -> UOp | None:
  """The unrounded f32 value of half node `n`, looking through movement ops (autodiff sums a matmul's gradient
  over a PERMUTE of the product): reduce(permute(a * b)) must still see the exact products, or every product is
  rounded to bf16 before the sum, and the GEMM matcher no longer sees sum(a * b)."""
  if n in wide:
    return wide[n]
  if n.op in _MOVE:
    inner = _wide(n.src[0], wide)
    if inner is not None:
      return UOp(n.op, dtypes.f32, (inner,), n.arg)
  return None


def _cast_under_views(dt, x: UOp) -> UOp | None:
  """cast(permute/reshape(x)) as permute/reshape(cast(x)), when the views include a PERMUTE.  They commute (the cast
  is elementwise), and a stored cast -- autocast's bf16 copy of an f32 weight read transposed, like GPT-2's tied
  lm_head, x @ wte.T -- is then laid out like its source: read and written coalesced, not one element per 1536-byte
  row, and the forward's and the backward's GEMMs share one copy."""
  views = []
  while x.op in (Ops.PERMUTE, Ops.RESHAPE):
    views.append(x)
    x = x.src[0]
  if not any(v.op is Ops.PERMUTE for v in views):
    return None
  out = UOp(Ops.CAST, dt, (x,))
  for v in reversed(views):
    out = UOp(v.op, dt, (out,), v.arg)
  return out


def legalize_halves(targets: list[UOp]) -> list[UOp]:
  """Rewrite `targets` so that no ALU op, REDUCE or SCATTER_ADD has a half-precision operand."""
  new: dict[UOp, UOp] = {}
  wide: dict[UOp, UOp] = {}      # half ALU node -> its f32 value before rounding (only REDUCE may use it)
  stack = [(t, False) for t in targets]
  while stack:
    n, expanded = stack.pop()
    if n in new:
      continue
    if not expanded:
      stack.append((n, True))
      stack.extend((s, False) for s in n.src if s not in new)
      continue
    src = tuple(new[s] for s in n.src)
    if n.op in _ALU and any(s.dtype in HALVES for s in src):
      out = UOp(n.op, dtypes.bool if n.op in CMP_OPS else dtypes.f32, tuple(_f32(s) for s in src), n.arg)
      if n.dtype in HALVES:
        wide[n] = out
        out = UOp(Ops.CAST, n.dtype, (out,))
    elif n.op is Ops.REDUCE and n.dtype in HALVES:
      x = _wide(n.src[0], wide)
      x = _f32(src[0]) if x is None else x
      out = UOp(Ops.CAST, n.dtype, (UOp(Ops.REDUCE, dtypes.f32, (x,), n.arg),))
    elif n.op is Ops.SCATTER_ADD and n.dtype in HALVES:
      out = UOp(Ops.CAST, n.dtype, (UOp(Ops.SCATTER_ADD, dtypes.f32, (src[0], _f32(src[1])), n.arg),))
    elif n.op is Ops.CAST and n.dtype in HALVES and (moved := _cast_under_views(n.dtype, src[0])) is not None:
      out = moved
    else:
      out = n if all(a is b for a, b in zip(src, n.src)) else UOp(n.op, n.dtype, src, n.arg)
    new[n] = out
  return [new[t] for t in targets]
