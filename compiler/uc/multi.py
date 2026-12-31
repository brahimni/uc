"""Week 10: Stage 1 multi-device tensors, Placement propagation, and Ring AllReduce.

Follows docs/v1-design.md & docs/week10/lecture.md:
  * Each sharded Tensor carries a Stage 1 `Placement(devices, shard_axis, partial_op)`
    and a tuple of concrete per-device shard `Tensor`s (`CPU:0..N`, etc.).
  * Collectives (`ring_allreduce`, `naive_allreduce`, `allgather`) are built strictly
    from device-to-device `.to(dev)` copies and `uc` add/max/min kernels.
  * Autodiff runs at Stage 1 on logical `Placement` (single logical cotangent `1.0`
    on a replicated scalar loss, no N× gradient bug).
"""
from __future__ import annotations
import math
import os
import sys
from typing import Callable
from uc.dtype import DType, dtypes
from uc.ir import Placement
from uc.uop import Ops


def _debug_reshard(msg: str) -> None:
  if int(os.environ.get("DEBUG", "0")) >= 1:
    print(f"[multi] {msg}", file=sys.stderr)


def _combine_op(a, b, op: str):
  if op == "add":
    return a + b
  if op == "max":
    return a.maximum(b)
  if op == "min":
    return a.minimum(b)
  raise ValueError(f"unsupported collective reduction op {op!r}")


def _chunk_bounds(total: int, n: int) -> list[tuple[int, int]]:
  """Partition [0, total) into n contiguous slices (handles non-multiples without zero-padding)."""
  base, rem = divmod(total, n)
  bounds: list[tuple[int, int]] = []
  cur = 0
  for i in range(n):
    sz = base + (1 if i < rem else 0)
    bounds.append((cur, cur + sz))
    cur += sz
  return bounds


def ring_allreduce(shards: tuple, op: str = "add") -> tuple:
  """Bandwidth-optimal Ring AllReduce (reduce-scatter + all-gather) via peer `.to()` copies."""
  from uc.tensor import Tensor

  n = len(shards)
  if n <= 1:
    return shards
  devs = tuple(s._device for s in shards)
  orig_shape = shards[0].shape
  total = math.prod(orig_shape)

  with Tensor.no_grad():
    if total == 0:
      return shards

    if total < n:
      # Fewer elements than devices (e.g. scalar M == 1): ring accumulate + ring broadcast
      acc = shards[0].realize()
      for r in range(1, n):
        acc = _combine_op(acc.to(devs[r]), shards[r], op).realize()
      out = [None] * n
      cur = acc
      out[n - 1] = cur
      for step in range(1, n):
        r = (n - 1 + step) % n
        cur = cur.to(devs[r]).realize()
        out[r] = cur
      return tuple(out)

    # Split each flattened shard into n contiguous chunks (no zero padding -> exact for max/min!)
    bounds = _chunk_bounds(total, n)
    chunks: list[list] = []
    for r in range(n):
      flat = shards[r].reshape(total)
      chunks.append([flat.shrink(((lo, hi),)).contiguous().realize() for lo, hi in bounds])

    # Phase 1: Reduce-Scatter (n - 1 ring steps)
    for step in range(n - 1):
      to_send = [(r, (r - step) % n) for r in range(n)]
      # Transfer concurrently around ring
      recv: dict[tuple[int, int], object] = {}
      for src_r, cid in to_send:
        dst_r = (src_r + 1) % n
        recv[(dst_r, cid)] = chunks[src_r][cid].to(devs[dst_r])
      for dst_r, cid in recv:
        chunks[dst_r][cid] = _combine_op(chunks[dst_r][cid], recv[(dst_r, cid)], op).realize()

    # Phase 2: All-Gather (n - 1 ring steps)
    for step in range(n - 1):
      to_send = [(r, (r + 1 - step) % n) for r in range(n)]
      recv = {}
      for src_r, cid in to_send:
        dst_r = (src_r + 1) % n
        recv[(dst_r, cid)] = chunks[src_r][cid].to(devs[dst_r]).realize()
      for dst_r, cid in recv:
        chunks[dst_r][cid] = recv[(dst_r, cid)]

    # Reassemble full tensor on each device
    return tuple(Tensor.cat(*chunks[r], dim=0).reshape(orig_shape).realize() for r in range(n))


def naive_allreduce(shards: tuple, op: str = "add") -> tuple:
  """Gather-to-rank-0 then broadcast AllReduce (baseline for comparison against ring)."""
  from uc.tensor import Tensor

  n = len(shards)
  if n <= 1:
    return shards
  devs = tuple(s._device for s in shards)
  with Tensor.no_grad():
    acc = shards[0].realize()
    for r in range(1, n):
      acc = _combine_op(acc, shards[r].to(devs[0]), op).realize()
    return tuple(acc if r == 0 else acc.to(devs[r]).realize() for r in range(n))


def allgather(shards: tuple, axis: int) -> tuple:
  """Gather shards concatenated along `axis` onto every device via peer `.to()` copies."""
  from uc.tensor import Tensor

  n = len(shards)
  if n <= 1:
    return shards
  devs = tuple(s._device for s in shards)
  with Tensor.no_grad():
    realized = tuple(s.realize() for s in shards)
    out = []
    for dst_r in range(n):
      parts = [realized[src_r] if src_r == dst_r else realized[src_r].to(devs[dst_r]) for src_r in range(n)]
      out.append(Tensor.cat(*parts, dim=axis).realize())
    return tuple(out)


def _split_local_replicated(shards: tuple, axis: int, logical_shape: tuple[int, ...]) -> tuple:
  """Zero-comm local shrink of replicated shards along `axis`."""
  from uc.tensor import Tensor

  n = len(shards)
  dim = logical_shape[axis]
  if dim % n != 0:
    raise ValueError(f"cannot evenly shard axis {axis} of size {dim} across {n} devices")
  chunk = dim // n
  with Tensor.no_grad():
    out = []
    for r, s in enumerate(shards):
      pairs = tuple((r * chunk, (r + 1) * chunk) if i == axis else (0, d) for i, d in enumerate(logical_shape))
      out.append(s.shrink(pairs))
    return tuple(out)


def _make_sharded(
  shards: tuple,
  placement: Placement,
  logical_shape: tuple[int, ...],
  logical_dtype: DType,
  parents: tuple = (),
  vjp: Callable | None = None,
  requires_grad: bool | None = None,
):
  from uc.tensor import Tensor

  self = object.__new__(Tensor)
  self._uop = None
  self._buf = None
  self._live_bufs = frozenset()
  self._placement = placement
  self._shards = shards
  self._logical_shape = tuple(logical_shape)
  self._logical_dtype = logical_dtype
  self._device = placement.devices
  if requires_grad is None:
    need_grad = Tensor._grad_enabled and any(p.requires_grad for p in parents)
  else:
    need_grad = bool(requires_grad)
  self._parents = parents if (need_grad and parents) else ()
  self._multi_vjp = vjp if (need_grad and parents) else None
  self.requires_grad = need_grad
  self.grad = None
  return self


def _ensure_sharded(t, devices: tuple[str, ...]):
  """Wrap a single-device Tensor (or scalar constant) as a Replicated sharded Tensor."""
  from uc.tensor import Tensor

  if t._placement is not None:
    if t._placement.devices != devices:
      raise ValueError(f"device mesh mismatch: {t._placement.devices} vs {devices}")
    return t
  with Tensor.no_grad():
    base = t.realize() if t._buf is None else t
    shards = tuple(base.to(d) if base._device != d else base for d in devices)
  return _make_sharded(
    shards, Placement(devices, None), t.shape, t.dtype,
    parents=(t,) if t.requires_grad else (),
    vjp=(lambda gy: (_gather_to_single(gy, t._device),)) if t.requires_grad else None,
  )


def _gather_to_single(t, device: str):
  """Gather a sharded Tensor back to a single-device Tensor."""
  from uc.tensor import Tensor

  if t._placement is None:
    return t.to(device)
  pl = t._placement
  shards = t._shards
  with Tensor.no_grad():
    if pl.partial_op is not None:
      shards = ring_allreduce(shards, pl.partial_op)
    if pl.shard_axis is None:
      return shards[0].to(device)
    parts = [s.to(device) for s in shards]
    return Tensor.cat(*parts, dim=pl.shard_axis)


def _resolve_partial(t):
  """Convert a Partial(op) Tensor to Replicated via Ring AllReduce."""
  pl = t._placement
  if pl is None or pl.partial_op is None:
    return t
  _debug_reshard(f"resolve partial({pl.partial_op}) -> replicated on {pl.devices}")
  reduced = ring_allreduce(t._shards, pl.partial_op)
  new_pl = Placement(pl.devices, None)
  return _make_sharded(
    reduced, new_pl, t._logical_shape, t._logical_dtype,
    parents=(t,),
    vjp=lambda gy: (gy,),
  )


def redistribute(t, target: Placement):
  """Explicit Stage 1 REDISTRIBUTE transition between Placements on the same mesh."""
  from uc.tensor import Tensor

  pl = t._placement
  assert pl is not None
  if pl.devices != target.devices:
    raise ValueError(f"redistribute mesh mismatch: {pl.devices} vs {target.devices}")
  if pl == target:
    return t

  cur_shards = t._shards
  cur_ax = pl.shard_axis
  if pl.partial_op is not None:
    _debug_reshard(f"allreduce({pl.partial_op}) on {pl.devices}")
    cur_shards = ring_allreduce(cur_shards, pl.partial_op)
    cur_ax = None

  tgt_ax = target.shard_axis
  if tgt_ax is not None:
    tgt_ax = tgt_ax + len(t._logical_shape) if tgt_ax < 0 else tgt_ax
    if not 0 <= tgt_ax < len(t._logical_shape):
      raise ValueError(f"shard axis {tgt_ax} out of range for shape {t._logical_shape}")
    if t._logical_shape[tgt_ax] % len(pl.devices) != 0:
      raise ValueError(f"cannot evenly shard axis {tgt_ax} of size {t._logical_shape[tgt_ax]} across {len(pl.devices)} devices")
  new_pl = Placement(pl.devices, tgt_ax)

  if cur_ax == tgt_ax:
    new_shards = cur_shards
  elif cur_ax is None and tgt_ax is not None:
    _debug_reshard(f"replicated -> shard({tgt_ax}) (local shrink, 0 comm)")
    new_shards = _split_local_replicated(cur_shards, tgt_ax, t._logical_shape)
  elif cur_ax is not None and tgt_ax is None:
    _debug_reshard(f"shard({cur_ax}) -> replicated (allgather)")
    new_shards = allgather(cur_shards, cur_ax)
  else:
    _debug_reshard(f"shard({cur_ax}) -> shard({tgt_ax}) (allgather + local shrink)")
    gathered = allgather(cur_shards, cur_ax)
    new_shards = _split_local_replicated(gathered, tgt_ax, t._logical_shape)

  return _make_sharded(
    new_shards, new_pl, t._logical_shape, t._logical_dtype,
    parents=(t,),
    vjp=lambda gy, orig_pl=Placement(pl.devices, pl.shard_axis): (redistribute(gy, orig_pl),),
  )


def shard_tensor(t, devices: tuple[str, ...], axis: int | None):
  """Implementation of `Tensor.shard(devices, axis)`."""
  from uc.tensor import Tensor

  devs = tuple(devices)
  if not devs:
    raise ValueError("shard() requires at least one device")
  if axis is not None:
    ax = axis + t.ndim if axis < 0 else axis
    if not 0 <= ax < t.ndim:
      raise ValueError(f"shard axis {axis} out of range for shape {t.shape}")
    if t.shape[ax] % len(devs) != 0:
      raise ValueError(f"cannot evenly shard axis {ax} of size {t.shape[ax]} across {len(devs)} devices")
  else:
    ax = None

  if t._placement is not None and t._placement.devices == devs:
    return redistribute(t, Placement(devs, ax))

  is_leaf = not t._parents
  with Tensor.no_grad():
    base = _gather_to_single(t, devs[0]) if t._placement is not None else t.realize()
    if ax is None:
      shards = tuple(base.to(d) if d != base._device else Tensor(base.numpy(), dtype=base.dtype, device=d) for d in devs)
    else:
      chunk = t.shape[ax] // len(devs)
      shards = []
      for r, d in enumerate(devs):
        pairs = tuple((r * chunk, (r + 1) * chunk) if i == ax else (0, s) for i, s in enumerate(t.shape))
        sub = base.shrink(pairs).contiguous().realize()
        shards.append(sub.to(d) if d != base._device else sub)
      shards = tuple(shards)

  if is_leaf:
    # Per docs/tensor-api.md: sharding a leaf returns a new leaf preserving requires_grad
    return _make_sharded(shards, Placement(devs, ax), t.shape, t.dtype, parents=(), requires_grad=t.requires_grad)

  return _make_sharded(
    shards, Placement(devs, ax), t.shape, t.dtype,
    parents=(t,) if t.requires_grad else (),
    vjp=(lambda gy: (_gather_to_single(gy, t._device),)) if t.requires_grad else None,
  )


def realize_multi(t) -> None:
  """Realize every shard of a sharded Tensor."""
  for s in t._shards:
    s.realize()


def numpy_multi(t):
  """Gather a sharded Tensor to a single numpy array."""
  import numpy as np

  realize_multi(t)
  pl = t._placement
  shards = t._shards
  if pl.partial_op is not None:
    shards = ring_allreduce(shards, pl.partial_op)
  if pl.shard_axis is None:
    return shards[0].numpy()
  return np.concatenate([s.numpy() for s in shards], axis=pl.shard_axis)


def assign_multi(dst, other) -> None:
  """Versioned in-place assign across all shards of `dst`."""
  from uc.tensor import Tensor

  pl = dst._placement
  if other._placement is None:
    other_s = shard_tensor(other, pl.devices, pl.shard_axis)
  elif other._placement != pl:
    other_s = redistribute(other, pl)
  else:
    other_s = other
  if other_s.shape != dst.shape:
    raise ValueError(f"assign shape mismatch: {dst.shape} vs {other_s.shape}")
  if other_s.dtype != dst.dtype:
    raise ValueError(f"assign dtype mismatch: {dst.dtype} vs {other_s.dtype}")
  with Tensor.no_grad():
    new_shards = []
    for ds, os_ in zip(dst._shards, other_s._shards):
      os_.realize()
      ds.assign(os_)
      new_shards.append(ds)
  dst._shards = tuple(new_shards)
  dst._parents = ()
  dst._multi_vjp = None


def _broadcast_shape(s1: tuple[int, ...], s2: tuple[int, ...]) -> tuple[int, ...]:
  r = max(len(s1), len(s2))
  a = (1,) * (r - len(s1)) + s1
  b = (1,) * (r - len(s2)) + s2
  out = []
  for x, y in zip(a, b):
    if x == y:
      out.append(x)
    elif x == 1:
      out.append(y)
    elif y == 1:
      out.append(x)
    else:
      raise ValueError(f"cannot broadcast shapes {s1} and {s2}")
  return tuple(out)


def _broadcast_multi(t, target: tuple[int, ...]):
  if t.shape == target:
    return t
  cur = t
  if cur.ndim < len(target):
    cur = multi_reshape(cur, (1,) * (len(target) - cur.ndim) + cur.shape)
  return multi_expand(cur, target)


def _unbroadcast_multi(g, orig_shape: tuple[int, ...]):
  if g.shape == orig_shape:
    return g
  if orig_shape == ():
    return g.sum()
  pad = len(g.shape) - len(orig_shape)
  red_axes = list(range(pad))
  for i, d in enumerate(orig_shape):
    if d == 1 and g.shape[pad + i] != 1:
      red_axes.append(pad + i)
  cur = g.sum(axis=tuple(red_axes)) if red_axes else g
  return cur.reshape(orig_shape)


# ------------------------------------------------------------------ unary / cast / contiguous
def multi_unary(t, op: Ops):
  from uc.tensor import Tensor

  t = _resolve_partial(t)
  with Tensor.no_grad():
    shards = tuple(s._unary(op) for s in t._shards)

  def vjp(gy):
    if op is Ops.NEG:
      return (-gy,)
    if op is Ops.EXP2:
      return (gy * out * math.log(2.0),)
    if op is Ops.LOG2:
      return (gy / (t * math.log(2.0)),)
    if op is Ops.SQRT:
      return (gy * 0.5 / out,)
    if op is Ops.SIN:
      return (gy * (t + (math.pi / 2.0)).sin(),)
    if op is Ops.RECIP:
      return (-(gy * out * out),)
    return (None,)

  out = _make_sharded(shards, t._placement, t.shape, t.dtype, parents=(t,), vjp=vjp)
  return out


def multi_cast(t, dtype: DType):
  from uc.tensor import Tensor

  if t.dtype == dtype:
    return t
  t = _resolve_partial(t)
  with Tensor.no_grad():
    shards = tuple(s.cast(dtype) for s in t._shards)

  def vjp(gy):
    if t.dtype.is_float and dtype.is_float:
      return (gy.cast(t.dtype),)
    return (None,)

  return _make_sharded(shards, t._placement, t.shape, dtype, parents=(t,), vjp=vjp)


def multi_contiguous(t):
  from uc.tensor import Tensor

  t = _resolve_partial(t)
  with Tensor.no_grad():
    shards = tuple(s.contiguous() for s in t._shards)
  return _make_sharded(shards, t._placement, t.shape, t.dtype, parents=(t,), vjp=lambda gy: (gy,))


# ------------------------------------------------------------------ binary & where
def multi_binop(a, b, op: Ops, out_dt: DType | None = None):
  from uc.tensor import Tensor

  devs = a._placement.devices if a._placement is not None else b._placement.devices
  sa = _ensure_sharded(a, devs)
  sb = _ensure_sharded(b, devs)
  sa = _resolve_partial(sa)
  sb = _resolve_partial(sb)
  if sa.dtype != sb.dtype:
    raise ValueError(f"{op.name}: dtype mismatch {sa.dtype} vs {sb.dtype}")

  out_s = _broadcast_shape(sa.shape, sb.shape)
  ab = _broadcast_multi(sa, out_s)
  bb = _broadcast_multi(sb, out_s)

  # Align placements (zero-comm shrink when Replicated meets Sharded; reshard on axis mismatch)
  ap, bp = ab._placement, bb._placement
  if ap.shard_axis is not None and bp.shard_axis is None:
    tgt_pl = ap
    bb = redistribute(bb, tgt_pl)
  elif ap.shard_axis is None and bp.shard_axis is not None:
    tgt_pl = bp
    ab = redistribute(ab, tgt_pl)
  elif ap.shard_axis != bp.shard_axis:
    tgt_pl = ap
    bb = redistribute(bb, tgt_pl)
  else:
    tgt_pl = ap

  dt = out_dt if out_dt is not None else sa.dtype
  with Tensor.no_grad():
    shards = tuple(x._binop(y, op, out_dt=dt) for x, y in zip(ab._shards, bb._shards))

  def vjp(gy):
    if op is Ops.ADD:
      return (gy, gy)
    if op is Ops.SUB:
      return (gy, -gy)
    if op is Ops.MUL:
      return (gy * bb, gy * ab)
    if op is Ops.DIV:
      return (gy / bb, -(gy * ab) / (bb * bb))
    if op in (Ops.MAX, Ops.MIN):
      eq = (ab == bb)
      pick_a = (bb < ab) if op is Ops.MAX else (ab < bb)
      gh = gy * 0.5
      ga = eq.where(gh, pick_a.where(gy, 0.0))
      gb = eq.where(gh, pick_a.where(0.0, gy))
      return (ga, gb)
    return (None, None)

  return _make_sharded(shards, tgt_pl, out_s, dt, parents=(ab, bb), vjp=vjp)


def multi_where(cond, a, b):
  from uc.tensor import Tensor

  devs = None
  for x in (cond, a, b):
    if x._placement is not None:
      devs = x._placement.devices
      break
  assert devs is not None
  sc = _resolve_partial(_ensure_sharded(cond, devs))
  sa = _resolve_partial(_ensure_sharded(a, devs))
  sb = _resolve_partial(_ensure_sharded(b, devs))
  if sa.dtype != sb.dtype:
    raise ValueError(f"where: dtype mismatch {sa.dtype} vs {sb.dtype}")

  out_s = _broadcast_shape(_broadcast_shape(sc.shape, sa.shape), sb.shape)
  cb = _broadcast_multi(sc, out_s)
  ab = _broadcast_multi(sa, out_s)
  bb = _broadcast_multi(sb, out_s)

  tgt_ax = None
  for x in (ab, bb, cb):
    if x._placement.shard_axis is not None:
      tgt_ax = x._placement.shard_axis
      break
  tgt_pl = Placement(devs, tgt_ax)
  cb = redistribute(cb, tgt_pl)
  ab = redistribute(ab, tgt_pl)
  bb = redistribute(bb, tgt_pl)

  with Tensor.no_grad():
    shards = tuple(c_.where(a_, b_) for c_, a_, b_ in zip(cb._shards, ab._shards, bb._shards))

  def vjp(gy):
    z = 0.0 if sa.dtype.is_float else 0
    return (None, cb.where(gy, z), cb.where(z, gy))

  return _make_sharded(shards, tgt_pl, out_s, sa.dtype, parents=(cb, ab, bb), vjp=vjp)


# ------------------------------------------------------------------ reductions
def _unreduce_multi(u, axes: tuple[int, ...], orig_shape: tuple[int, ...]):
  if not axes:
    return u
  aset = set(axes)
  kept = tuple(1 if i in aset else orig_shape[i] for i in range(len(orig_shape)))
  cur = u.reshape(kept) if u.shape != kept else u
  return cur.expand(orig_shape) if kept != orig_shape else cur


def multi_reduce(t, rop: str, axes: tuple[int, ...], keepdim: bool):
  from uc.tensor import Tensor

  if not axes:
    return t
  t = _resolve_partial(t)
  pl = t._placement
  orig_shape = t.shape
  aset = set(axes)
  reduced_sharded = pl.shard_axis is not None and pl.shard_axis in aset

  with Tensor.no_grad():
    local_shards = tuple(s._reduce(rop, axes, keepdim=False) for s in t._shards)
    if reduced_sharded:
      _debug_reshard(f"reduce({rop}) on sharded axis {pl.shard_axis} -> ring_allreduce")
      out_shards = ring_allreduce(local_shards, rop)
      new_ax = None
    else:
      out_shards = local_shards
      if pl.shard_axis is None:
        new_ax = None
      else:
        shift = sum(1 for a in axes if a < pl.shard_axis)
        new_ax = pl.shard_axis - shift

  out_shape = tuple(d for i, d in enumerate(orig_shape) if i not in aset)
  new_pl = Placement(pl.devices, new_ax)

  def vjp(gy):
    g_exp = _unreduce_multi(gy, axes, orig_shape)
    if rop == "add":
      if g_exp._placement != t._placement:
        g_exp = redistribute(g_exp, t._placement)
      return (g_exp,)
    if rop in ("max", "min"):
      out_exp = _unreduce_multi(out, axes, orig_shape)
      eq = (t == out_exp).cast(t.dtype)
      cnt = eq.sum(axis=axes, keepdim=False)
      cnt_exp = _unreduce_multi(cnt, axes, orig_shape)
      res = (g_exp * eq) / cnt_exp
      if res._placement != t._placement:
        res = redistribute(res, t._placement)
      return (res,)
    raise ValueError(f"unsupported reduce VJP for {rop!r}")

  out = _make_sharded(out_shards, new_pl, out_shape, t.dtype, parents=(t,), vjp=vjp)
  if keepdim:
    ks = tuple(1 if i in aset else d for i, d in enumerate(orig_shape))
    out = multi_reshape(out, ks)
  return out


# ------------------------------------------------------------------ movement ops
def multi_reshape(t, target: tuple[int, ...]):
  from uc.tensor import Tensor

  if target == t.shape:
    return t
  t = _resolve_partial(t)
  pl = t._placement
  n = len(pl.devices)
  in_s = t.shape

  if pl.shard_axis is None:
    with Tensor.no_grad():
      shards = tuple(s.reshape(target) for s in t._shards)
    return _make_sharded(shards, pl, target, t.dtype, parents=(t,), vjp=lambda gy: (multi_reshape(gy, in_s),))

  ax = pl.shard_axis
  pre_in = math.prod(in_s[:ax])
  dim_in = in_s[ax]
  post_in = math.prod(in_s[ax + 1:])

  # Case 1: exact axis mapping (zero comm)
  for oax, od in enumerate(target):
    if math.prod(target[:oax]) == pre_in and od == dim_in and math.prod(target[oax + 1:]) == post_in:
      st = (*target[:oax], od // n, *target[oax + 1:])
      with Tensor.no_grad():
        shards = tuple(s.reshape(st) for s in t._shards)
      return _make_sharded(shards, Placement(pl.devices, oax), target, t.dtype, parents=(t,), vjp=lambda gy: (multi_reshape(gy, in_s),))

  # Case 2: outermost shard axis split or merged into another outermost divisible axis (zero comm)
  if pre_in == 1 and target and target[0] % n == 0:
    st = (target[0] // n, *target[1:])
    if math.prod(st) == t._shards[0].numel():
      with Tensor.no_grad():
        shards = tuple(s.reshape(st) for s in t._shards)
      return _make_sharded(shards, Placement(pl.devices, 0), target, t.dtype, parents=(t,), vjp=lambda gy: (multi_reshape(gy, in_s),))

  # Fallback: gather to Replicated, then reshape
  rep = redistribute(t, Placement(pl.devices, None))
  return multi_reshape(rep, target)


def multi_permute(t, perm: tuple[int, ...]):
  from uc.tensor import Tensor

  if perm == tuple(range(t.ndim)):
    return t
  t = _resolve_partial(t)
  pl = t._placement
  new_shape = tuple(t.shape[p] for p in perm)
  if pl.shard_axis is None:
    new_ax = None
  else:
    new_ax = perm.index(pl.shard_axis)
  inv = [0] * len(perm)
  for i, p in enumerate(perm):
    inv[p] = i
  inv_t = tuple(inv)
  with Tensor.no_grad():
    shards = tuple(s.permute(*perm) for s in t._shards)
  return _make_sharded(
    shards, Placement(pl.devices, new_ax), new_shape, t.dtype,
    parents=(t,),
    vjp=lambda gy: (multi_permute(gy, inv_t),),
  )


def multi_expand(t, target: tuple[int, ...]):
  from uc.tensor import Tensor

  xs = t.shape
  if target == xs:
    return t
  t = _resolve_partial(t)
  pl = t._placement
  if pl.shard_axis is not None and xs[pl.shard_axis] != target[pl.shard_axis]:
    t = redistribute(t, Placement(pl.devices, None))
    pl = t._placement
  n = len(pl.devices)
  st = tuple(target[i] // n if pl.shard_axis == i else target[i] for i in range(len(target)))
  with Tensor.no_grad():
    shards = tuple(s.expand(*st) for s in t._shards)

  def vjp(gy):
    red_axes = tuple(i for i in range(len(xs)) if xs[i] == 1 and target[i] != 1)
    if not red_axes:
      return (gy,)
    return (gy.sum(axis=red_axes).reshape(xs),)

  return _make_sharded(shards, pl, target, t.dtype, parents=(t,), vjp=vjp)


def multi_pad(t, pairs: tuple[tuple[int, int], ...]):
  from uc.tensor import Tensor

  if all(b == 0 and e == 0 for b, e in pairs):
    return t
  t = _resolve_partial(t)
  pl = t._placement
  if pl.shard_axis is not None and pairs[pl.shard_axis] != (0, 0):
    t = redistribute(t, Placement(pl.devices, None))
    pl = t._placement
  new_shape = tuple(d + b + e for d, (b, e) in zip(t.shape, pairs))
  with Tensor.no_grad():
    shards = tuple(s.pad(pairs) for s in t._shards)
  inv_pairs = tuple((b, b + d) for (b, _), d in zip(pairs, t.shape))
  return _make_sharded(shards, pl, new_shape, t.dtype, parents=(t,), vjp=lambda gy: (multi_shrink(gy, inv_pairs),))


def multi_shrink(t, pairs: tuple[tuple[int, int], ...]):
  from uc.tensor import Tensor

  if all(s == 0 and e == d for (s, e), d in zip(pairs, t.shape)):
    return t
  t = _resolve_partial(t)
  pl = t._placement
  if pl.shard_axis is not None and pairs[pl.shard_axis] != (0, t.shape[pl.shard_axis]):
    t = redistribute(t, Placement(pl.devices, None))
    pl = t._placement
  new_shape = tuple(e - s for s, e in pairs)
  n = len(pl.devices)
  sp = tuple((0, t.shape[i] // n) if pl.shard_axis == i else pairs[i] for i in range(len(pairs)))
  with Tensor.no_grad():
    shards = tuple(s.shrink(sp) for s in t._shards)
  inv_pairs = tuple((lo, d - hi) for (lo, hi), d in zip(pairs, t.shape))
  return _make_sharded(shards, pl, new_shape, t.dtype, parents=(t,), vjp=lambda gy: (multi_pad(gy, inv_pairs),))


def multi_flip(t, axes: tuple[int, ...]):
  from uc.tensor import Tensor

  if not axes:
    return t
  t = _resolve_partial(t)
  pl = t._placement
  if pl.shard_axis is not None and pl.shard_axis in axes:
    t = redistribute(t, Placement(pl.devices, None))
    pl = t._placement
  with Tensor.no_grad():
    shards = tuple(s.flip(*axes) for s in t._shards)
  return _make_sharded(shards, pl, t.shape, t.dtype, parents=(t,), vjp=lambda gy: (multi_flip(gy, axes),))


def multi_gather(src, idx, axis: int):
  from uc.tensor import Tensor

  devs = src._placement.devices if src._placement is not None else idx._placement.devices
  ss = _resolve_partial(_ensure_sharded(src, devs))
  si = _resolve_partial(_ensure_sharded(idx, devs))
  a = axis + ss.ndim if axis < 0 else axis

  sp, ip = ss._placement, si._placement
  if sp.shard_axis is None and ip.shard_axis is not None:
    out_ax = a + ip.shard_axis
  elif sp.shard_axis is not None and sp.shard_axis != a and ip.shard_axis is None:
    out_ax = sp.shard_axis if sp.shard_axis < a else sp.shard_axis + si.ndim - 1
  elif sp.shard_axis is None and ip.shard_axis is None:
    out_ax = None
  else:
    ss = redistribute(ss, Placement(devs, None))
    si = redistribute(si, Placement(devs, None))
    out_ax = None

  out_shape = ss.shape[:a] + si.shape + ss.shape[a + 1:]
  with Tensor.no_grad():
    shards = tuple(x.gather(y, axis=a) for x, y in zip(ss._shards, si._shards))

  def vjp(gy):
    # Scatter-add on each device; if src was replicated and idx was sharded, ring_allreduce!
    with Tensor.no_grad():
      local_g = []
      for r in range(len(devs)):
        from uc.uop import UOp
        from uc.tensor import Tensor as T
        s_sh = ss._shards[r]
        i_sh = si._shards[r]
        g_sh = gy._shards[r]
        u = UOp(Ops.SCATTER_ADD, ss.dtype, (i_sh._uop, g_sh._uop), (s_sh.shape, a))
        local_g.append(T._from_uop(u, (i_sh, g_sh), s_sh._device).realize())
      if sp.shard_axis is None and ip.shard_axis is not None:
        reduced = ring_allreduce(tuple(local_g), "add")
        return (_make_sharded(reduced, Placement(devs, None), ss.shape, ss.dtype), None)
      return (_make_sharded(tuple(local_g), sp, ss.shape, ss.dtype), None)

  return _make_sharded(shards, Placement(devs, out_ax), out_shape, ss.dtype, parents=(ss, si), vjp=vjp)


def multi_cat(ts: tuple, dim: int):
  from uc.tensor import Tensor

  devs = next(t._placement.devices for t in ts if t._placement is not None)
  st = [_resolve_partial(_ensure_sharded(t, devs)) for t in ts]
  d = dim + st[0].ndim if dim < 0 else dim
  tgt_ax = None
  for t in st:
    if t._placement.shard_axis is not None and t._placement.shard_axis != d:
      tgt_ax = t._placement.shard_axis
      break
  tgt_pl = Placement(devs, tgt_ax)
  st = [redistribute(t, tgt_pl) for t in st]
  out_shape = tuple(sum(t.shape[i] for t in st) if i == d else st[0].shape[i] for i in range(st[0].ndim))
  with Tensor.no_grad():
    shards = tuple(Tensor.cat(*[t._shards[r] for t in st], dim=d) for r in range(len(devs)))

  def vjp(gy):
    outs = []
    off = 0
    for t in st:
      sz = t.shape[d]
      pairs = tuple((off, off + sz) if i == d else (0, s) for i, s in enumerate(out_shape))
      outs.append(multi_shrink(gy, pairs))
      off += sz
    return tuple(outs)

  return _make_sharded(shards, tgt_pl, out_shape, st[0].dtype, parents=tuple(st), vjp=vjp)


# ------------------------------------------------------------------ matmul & cross_entropy
def multi_matmul(a, b):
  from uc.tensor import Tensor

  devs = a._placement.devices if a._placement is not None else b._placement.devices
  sa = _resolve_partial(_ensure_sharded(a, devs))
  sb = _resolve_partial(_ensure_sharded(b, devs))

  a_1d = sa.ndim == 1
  b_1d = sb.ndim == 1
  a2 = sa.unsqueeze(0) if a_1d else sa
  b2 = sb.unsqueeze(-1) if b_1d else sb

  M, K = a2.shape[-2], a2.shape[-1]
  K2, N = b2.shape[-2], b2.shape[-1]
  if K != K2:
    raise ValueError(f"matmul shape mismatch: {sa.shape} @ {sb.shape}")

  batch = _broadcast_shape(a2.shape[:-2], b2.shape[:-2])
  out_shape = (*batch, M, N)
  ar, br = a2.ndim, b2.ndim
  a_ax = a2._placement.shard_axis
  b_ax = b2._placement.shard_axis

  # Shift batch axes to align with out_shape rank
  a_off = len(out_shape) - ar
  b_off = len(out_shape) - br

  if a_ax is None and b_ax is None:
    out_ax = None
    needs_ar = False
  elif a_ax == ar - 1 and b_ax == br - 2:
    # Sharded K (Megatron row-parallel / test_matmul_sharded_k): partial sums + 1 Ring AllReduce!
    out_ax = None
    needs_ar = True
  elif a_ax is None and b_ax == br - 1:
    # Column-parallel (Megatron W1): 0 comm!
    out_ax = len(out_shape) - 1
    needs_ar = False
  elif b_ax is None and a_ax == ar - 2:
    # Data-parallel / Row-parallel: 0 comm!
    out_ax = len(out_shape) - 2
    needs_ar = False
  elif a_ax is not None and a_ax < ar - 2 and b_ax is None and a2.shape[a_ax] == out_shape[a_ax + a_off]:
    out_ax = a_ax + a_off
    needs_ar = False
  elif b_ax is not None and b_ax < br - 2 and a_ax is None and b2.shape[b_ax] == out_shape[b_ax + b_off]:
    out_ax = b_ax + b_off
    needs_ar = False
  elif (a_ax is not None and a_ax < ar - 2 and b_ax is not None and b_ax < br - 2
        and a_ax + a_off == b_ax + b_off and a2.shape[a_ax] == b2.shape[b_ax]):
    out_ax = a_ax + a_off
    needs_ar = False
  else:
    # General fallback: gather RHS to Replicated, run along LHS shard axis (or gather both)
    if a_ax is not None and a_ax == ar - 1:
      a2 = redistribute(a2, Placement(devs, None))
      a_ax = None
    b2 = redistribute(b2, Placement(devs, None))
    b_ax = None
    out_ax = None if a_ax is None else a_ax + a_off
    needs_ar = False

  with Tensor.no_grad():
    local_shards = tuple(x @ y for x, y in zip(a2._shards, b2._shards))
    if needs_ar:
      _debug_reshard(f"matmul sharded K -> ring_allreduce on {devs}")
      out_shards = ring_allreduce(local_shards, "add")
    else:
      out_shards = local_shards

  def vjp(gy):
    ga = gy @ b2.transpose(-2, -1)
    gb = a2.transpose(-2, -1) @ gy
    if ga.shape != a2.shape:
      ga = _unbroadcast_multi(ga, a2.shape)
    if gb.shape != b2.shape:
      gb = _unbroadcast_multi(gb, b2.shape)
    if ga._placement != a2._placement:
      ga = redistribute(ga, a2._placement)
    if gb._placement != b2._placement:
      gb = redistribute(gb, b2._placement)
    return (ga, gb)

  out = _make_sharded(out_shards, Placement(devs, out_ax), out_shape, sa.dtype, parents=(a2, b2), vjp=vjp)
  if a_1d and b_1d:
    return out.reshape(())
  if a_1d:
    return out.squeeze(-2)
  if b_1d:
    return out.squeeze(-1)
  return out


def multi_cross_entropy(logits, labels):
  """Data-parallel cross_entropy: 0-comm local log_softmax/gather + 1 Ring AllReduce on scalar sum."""
  from uc.tensor import Tensor

  devs = logits._placement.devices if logits._placement is not None else labels._placement.devices
  sl = _resolve_partial(_ensure_sharded(logits, devs))
  sy = _resolve_partial(_ensure_sharded(labels, devs))
  if sl._placement.shard_axis == 0 and sy._placement.shard_axis == 0:
    n_total, c = sl.shape
    n_local = n_total // len(devs)
    lsm = sl.log_softmax(axis=-1)
    with Tensor.no_grad():
      local_picked = []
      for r in range(len(devs)):
        row_idx = Tensor.arange(n_local, dtype=dtypes.i32, device=devs[r])
        flat_idx = row_idx * c + sy._shards[r]
        local_picked.append(lsm._shards[r].reshape(n_local * c).gather(flat_idx, axis=0))

    def vjp_pick(gy):
      with Tensor.no_grad():
        local_gl = []
        for r in range(len(devs)):
          from uc.uop import UOp
          row_idx = Tensor.arange(n_local, dtype=dtypes.i32, device=devs[r])
          flat_idx = (row_idx * c + sy._shards[r]).realize()
          gs = gy._shards[r].realize()
          u = UOp(Ops.SCATTER_ADD, sl.dtype, (flat_idx._uop, gs._uop), ((n_local * c,), 0))
          local_gl.append(Tensor._from_uop(u, (flat_idx, gs), devs[r]).reshape(n_local, c).realize())
      return (_make_sharded(tuple(local_gl), lsm._placement, lsm.shape, lsm.dtype),)

    picked = _make_sharded(tuple(local_picked), Placement(devs, 0), (n_total,), sl.dtype, parents=(lsm,), vjp=vjp_pick)
    return -(picked.sum() / float(n_total))

  # General placement fallback
  lsm = sl.log_softmax(axis=-1)
  n, c = sl.shape
  row_idx = _ensure_sharded(Tensor.arange(n, dtype=dtypes.i32, device=devs[0]), devs)
  flat_idx = row_idx * c + sy
  picked = lsm.reshape(n * c).gather(flat_idx, axis=0)
  return -picked.mean()


# ------------------------------------------------------------------ Stage 1 logical autodiff
def backward_multi(loss) -> None:
  """Reverse-mode autodiff on Stage 1 logical sharded Tensors (single logical cotangent 1.0)."""
  from uc.tensor import Tensor

  if loss.numel() != 1:
    raise RuntimeError(f"backward() requires a scalar loss, got shape {loss.shape}")
  if not loss.dtype.is_float:
    raise RuntimeError(f"backward() requires a float tensor, got {loss.dtype}")
  if not loss.requires_grad:
    return

  loss_devs = loss._placement.devices
  topo: list = []
  visited: set = set()
  stack: list[tuple[object, bool]] = [(loss, False)]
  while stack:
    t, exp = stack.pop()
    if t in visited:
      continue
    if exp:
      visited.add(t)
      topo.append(t)
      continue
    stack.append((t, True))
    for p in reversed(t._parents):
      if p.requires_grad and p not in visited:
        stack.append((p, False))

  with Tensor.no_grad():
    seed = Tensor.ones(loss.shape, dtype=loss.dtype).shard(loss_devs, None)
    grads: dict = {loss: seed}

    def add_grad(t, g):
      if t._placement is not None and g._placement is not None and g._placement != t._placement:
        g = redistribute(g, t._placement)
      if t in grads:
        grads[t] = grads[t] + g
      else:
        grads[t] = g

    for t in reversed(topo):
      if t not in grads or not t._parents:
        continue
      g = grads[t]
      if t._placement is not None and t._multi_vjp is not None:
        vjp = t._multi_vjp(g)
        for p, pg in zip(t._parents, vjp):
          if pg is not None and p.requires_grad:
            add_grad(p, pg)
      elif t._placement is None:
        # Single-device subtree reachable from a sharded graph
        from uc.autodiff import _vjp_uop
        gs = g if g._placement is None else _gather_to_single(g, t._device)
        vjp = _vjp_uop(t._uop, gs._uop)
        for p, pg_uop in zip(t._parents, vjp):
          if pg_uop is not None and p.requires_grad:
            add_grad(p, Tensor._from_uop(pg_uop, (), t._device))

    for t in topo:
      if not t._parents and t.requires_grad and t in grads:
        g = grads[t]
        if t._placement is not None:
          g = redistribute(g, t._placement)
          realize_multi(g)
        else:
          g = _gather_to_single(g, t._device) if g._placement is not None else g
          g.realize()
        t.grad = g if t.grad is None else (t.grad + g).realize()
