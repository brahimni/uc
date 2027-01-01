"""Week 6: Stage 1 reverse-mode automatic differentiation (docs/v1-design.md).

Runs strictly on Stage 1 functional tensor UOps (before bufferization or lowering),
respecting `detach()`, `Tensor.no_grad()`, tie-splitting for `max`/`min`, and
duplicate-index accumulation via `Ops.SCATTER_ADD` for `gather` / embeddings.
"""
from __future__ import annotations
import math
from uc.dtype import dtypes
from uc.errors import CompileError
from uc.parse import shape_of
from uc.schedule import realize_uops
from uc.symbolic import f32_to_bf16
from uc.uop import Ops, UOp

_LN2 = math.log(2.0)
_HALF_PI = math.pi / 2.0


def _c(dt, val) -> UOp:
  return UOp.const(dt, f32_to_bf16(float(val)) if dt == dtypes.bf16 else val)    # a bf16 CONST holds raw bits


def _expand_scalar(val: float, dt, shape: tuple[int, ...]) -> UOp:
  c = _c(dt, val)
  return c if shape == () else UOp(Ops.EXPAND, dt, (c,), shape)


def _reduce_axes_add(u: UOp, axes: tuple[int, ...]) -> UOp:
  """Sum `u` over arbitrary `axes` (dropping those axes)."""
  if not axes:
    return u
  xs = shape_of(u)
  axes_set = set(axes)
  keep = [i for i in range(len(xs)) if i not in axes_set]
  red = sorted(axes_set)
  perm = tuple(keep + red)
  pu = u if perm == tuple(range(len(xs))) else UOp(Ops.PERMUTE, u.dtype, (u,), perm)
  pop_axes = tuple(range(len(keep), len(xs)))
  return UOp(Ops.REDUCE, u.dtype, (pu,), ("add", pop_axes))


def _unreduce(u: UOp, red_axes: tuple[int, ...], orig_shape: tuple[int, ...]) -> UOp:
  """Inverse of reducing `orig_shape` over `red_axes`: insert size-1 dims and expand."""
  if not red_axes:
    return u
  axes_set = set(red_axes)
  # Wait: Ops.REDUCE may drop arbitrary axes (not necessarily trailing) in our IR.
  # Build the shape with 1s at the reduced positions in original order.
  kept_shape = tuple(1 if i in axes_set else orig_shape[i] for i in range(len(orig_shape)))
  ru = u if shape_of(u) == kept_shape else UOp(Ops.RESHAPE, u.dtype, (u,), kept_shape)
  return ru if kept_shape == orig_shape else UOp(Ops.EXPAND, u.dtype, (ru,), orig_shape)


def _vjp_uop(u: UOp, g: UOp) -> tuple[UOp | None, ...]:
  """Return tuple of cotangent UOps for `u.src`, given incoming cotangent `g`."""
  op = u.op
  dt = u.dtype
  s = shape_of(u)

  if op is Ops.CONST or op is Ops.TENSOR or op is Ops.DETACH or op is Ops.IOTA:
    return (None,) * len(u.src)

  if op is Ops.CONTIGUOUS:
    return (g,)

  if op is Ops.NEG:
    return (UOp(Ops.NEG, dt, (g,)),)

  if op is Ops.ADD:
    return (g, g)

  if op is Ops.SUB:
    return (g, UOp(Ops.NEG, dt, (g,)))

  if op is Ops.MUL:
    a, b = u.src
    return (UOp(Ops.MUL, dt, (g, b)), UOp(Ops.MUL, dt, (g, a)))

  if op is Ops.DIV:
    a, b = u.src
    ga = UOp(Ops.DIV, dt, (g, b))
    gb = UOp(Ops.DIV, dt, (UOp(Ops.NEG, dt, (UOp(Ops.MUL, dt, (g, a)),)), UOp(Ops.MUL, dt, (b, b))))
    return (ga, gb)

  if op is Ops.RECIP:
    x = u.src[0]
    return (UOp(Ops.NEG, dt, (UOp(Ops.MUL, dt, (g, UOp(Ops.MUL, dt, (u, u)))),)),)

  if op is Ops.SQRT:
    # d/dx sqrt(x) = 0.5 / sqrt(x)
    half = _expand_scalar(0.5, dt, s)
    return (UOp(Ops.DIV, dt, (UOp(Ops.MUL, dt, (g, half)), u)),)

  if op is Ops.EXP2:
    # d/dx 2^x = ln(2) * 2^x
    ln2 = _expand_scalar(_LN2, dt, s)
    return (UOp(Ops.MUL, dt, (UOp(Ops.MUL, dt, (g, u)), ln2)),)

  if op is Ops.LOG2:
    # d/dx log2(x) = 1 / (x * ln(2))
    x = u.src[0]
    ln2 = _expand_scalar(_LN2, dt, s)
    return (UOp(Ops.DIV, dt, (g, UOp(Ops.MUL, dt, (x, ln2)))),)

  if op is Ops.SIN:
    # d/dx sin(x) = cos(x) = sin(x + pi/2)
    x = u.src[0]
    hp = _expand_scalar(_HALF_PI, dt, s)
    cosx = UOp(Ops.SIN, dt, (UOp(Ops.ADD, dt, (x, hp)),))
    return (UOp(Ops.MUL, dt, (g, cosx)),)

  if op is Ops.WHERE:
    c, a, b = u.src
    z = _expand_scalar(0.0, dt, s)
    return (None, UOp(Ops.WHERE, dt, (c, g, z)), UOp(Ops.WHERE, dt, (c, z, g)))

  if op in (Ops.MAX, Ops.MIN):
    a, b = u.src
    z = _expand_scalar(0.0, dt, s)
    half = _expand_scalar(0.5, dt, s)
    eq = UOp(Ops.CMPEQ, dtypes.bool, (a, b))
    pick_a = UOp(Ops.CMPLT, dtypes.bool, (b, a)) if op is Ops.MAX else UOp(Ops.CMPLT, dtypes.bool, (a, b))
    gh = UOp(Ops.MUL, dt, (g, half))
    ga = UOp(Ops.WHERE, dt, (eq, gh, UOp(Ops.WHERE, dt, (pick_a, g, z))))
    gb = UOp(Ops.WHERE, dt, (eq, gh, UOp(Ops.WHERE, dt, (pick_a, z, g))))
    return (ga, gb)

  if op is Ops.CAST:
    sdt = u.src[0].dtype
    if sdt.is_float and dt.is_float:
      return (UOp(Ops.CAST, sdt, (g,)),)
    return (None,)

  if op is Ops.RESHAPE:
    xs = shape_of(u.src[0])
    return (UOp(Ops.RESHAPE, dt, (g,), xs),)

  if op is Ops.PERMUTE:
    perm = u.arg
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
      inv[p] = i
    return (UOp(Ops.PERMUTE, dt, (g,), tuple(inv)),)

  if op is Ops.EXPAND:
    xs = shape_of(u.src[0])
    if xs == ():
      return (_reduce_axes_add(g, tuple(range(len(s)))),)
    red_axes = tuple(d for d in range(len(xs)) if xs[d] == 1 and s[d] != 1)
    if not red_axes:
      return (g,)
    summed = _reduce_axes_add(g, red_axes)
    return (UOp(Ops.RESHAPE, dt, (summed,), xs),)

  if op is Ops.PAD:
    xs = shape_of(u.src[0])
    pairs = tuple((b, b + d) for (b, _), d in zip(u.arg, xs))
    return (UOp(Ops.SHRINK, dt, (g,), pairs),)

  if op is Ops.SHRINK:
    xs = shape_of(u.src[0])
    pairs = tuple((lo, d - hi) for (lo, hi), d in zip(u.arg, xs))
    return (UOp(Ops.PAD, dt, (g,), pairs),)

  if op is Ops.FLIP:
    return (UOp(Ops.FLIP, dt, (g,), u.arg),)

  if op is Ops.INDEX:
    xs = shape_of(u.src[0])
    idxs = u.arg
    gr = UOp(Ops.RESHAPE, dt, (g,), (1,) * len(xs))
    pairs = tuple((i, d - i - 1) for i, d in zip(idxs, xs))
    return (UOp(Ops.PAD, dt, (gr,), pairs),)

  if op is Ops.GATHER:
    src, idx = u.src
    axis = int(u.arg)
    return (UOp(Ops.SCATTER_ADD, dt, (idx, g), (shape_of(src), axis)), None)

  if op is Ops.REDUCE:
    x = u.src[0]
    rop, axes = u.arg
    xs = shape_of(x)
    if not axes:
      return (g,)
    g_exp = _unreduce(g, axes, xs)
    if rop == "add":
      return (g_exp,)
    if rop == "mul":
      out_exp = _unreduce(u, axes, xs)
      return (UOp(Ops.DIV, dt, (UOp(Ops.MUL, dt, (g_exp, out_exp)), x)),)
    if rop in ("max", "min"):
      out_exp = _unreduce(u, axes, xs)
      eq = UOp(Ops.CMPEQ, dtypes.bool, (x, out_exp))
      eq_f = UOp(Ops.CAST, dt, (eq,))
      cnt = _reduce_axes_add(eq_f, axes)
      cnt_exp = _unreduce(cnt, axes, xs)
      return (UOp(Ops.DIV, dt, (UOp(Ops.MUL, dt, (g_exp, eq_f)), cnt_exp)),)

  if op is Ops.ATTENTION:
    return _attention_vjp(u, g)

  if op in (Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE, Ops.AND, Ops.OR, Ops.XOR, Ops.NOT, Ops.SHL, Ops.SHR):
    return (None,) * len(u.src)

  raise CompileError(f"autodiff: no VJP rule for {op.name}")


def _attention_vjp(u: UOp, g: UOp) -> tuple[UOp, UOp, UOp]:
  """Fused attention backward (FlashAttention-2).  Three tensor-core kernels instead of the T x S matrices:
  L = logsumexp of the scores, dQ, and [dK | dV] packed.  delta = rowsum(dO * O) is an ordinary row reduction."""
  causal = u.arg[0]
  q, k, v = u.src
  (B, H, T, D), (_, Hk, S, _), E = shape_of(q), shape_of(k), shape_of(v)[3]
  f32 = lambda x: x if x.dtype == dtypes.f32 else UOp(Ops.CAST, dtypes.f32, (x,))
  if len(u.arg) > 1 and u.arg[1] == "fwdlse":
    # u = [O | L] (f32): L is read from the forward's output; only O's gradient reaches it (L has no users).
    col = lambda lo, hi: UOp(Ops.SHRINK, dtypes.f32, (u,), ((0, B), (0, H), (0, T), (lo, hi)))
    o, lse = col(0, E), UOp(Ops.RESHAPE, dtypes.f32, (col(E, E + 1),), (B, H, T))
    if g.op is Ops.PAD and g.arg == ((0, 0), (0, 0), (0, 0), (0, 1)):
      g = g.src[0]                                                     # pad(dO, one zero column) from the shrink
    else:
      g = UOp(Ops.SHRINK, g.dtype, (g,), ((0, B), (0, H), (0, T), (0, E)))
    if g.op is Ops.CAST and g.src[0].dtype == q.dtype:
      g = g.src[0]                                                     # dO arrived in the inputs' half type
    g = g if g.dtype == q.dtype else UOp(Ops.CAST, q.dtype, (g,))
    u = o
  else:
    lse = UOp(Ops.ATTENTION, dtypes.f32, (q, k, v), (causal, "lse"))
  delta = UOp(Ops.REDUCE, dtypes.f32, (UOp(Ops.MUL, dtypes.f32, (f32(g), f32(u))),), ("add", (3,)))
  ins = (q, k, v, g, lse, delta)
  dq = UOp(Ops.ATTENTION, q.dtype, ins, (causal, "dq"))
  dkv = UOp(Ops.ATTENTION, q.dtype, ins, (causal, "dkv"))              # (B, H, S, D + E), per query head
  if Hk != H:                                                          # grouped-query: sum each group's heads
    grouped = UOp(Ops.RESHAPE, q.dtype, (dkv,), (B, Hk, H // Hk, S, D + E))
    dkv = UOp(Ops.REDUCE, q.dtype, (grouped,), ("add", (2,)))
  dk = UOp(Ops.SHRINK, q.dtype, (dkv,), ((0, B), (0, Hk), (0, S), (0, D)))
  dv = UOp(Ops.SHRINK, q.dtype, (dkv,), ((0, B), (0, Hk), (0, S), (D, D + E)))
  return dq, dk, dv


def backward(loss) -> None:
  """Reverse-mode autodiff from scalar Tensor `loss` to all reachable `requires_grad=True` leaves."""
  if loss._placement is not None:
    from uc.multi import backward_multi
    backward_multi(loss)
    return
  from uc.tensor import Tensor

  if loss.numel() != 1:
    raise RuntimeError(f"backward() requires a scalar loss, got shape {loss.shape}")
  if not loss.dtype.is_float:
    raise RuntimeError(f"backward() requires a float tensor, got {loss.dtype}")
  if not loss.requires_grad:
    return

  # 1. Discover reachable Tensor nodes via _parents (respecting detach / no_grad)
  topo: list[Tensor] = []
  visited: set[Tensor] = set()
  stack: list[tuple[Tensor, bool]] = [(loss, False)]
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

  # 2. Seed loss gradient and walk in reverse topological order
  loss_g = _expand_scalar(1.0, loss.dtype, loss.shape)
  grads: dict[Tensor, UOp] = {loss: loss_g}
  leaf_bufs: set = set()
  for t in topo:
    leaf_bufs.update(t._live_bufs)
    if t._buf is not None:
      leaf_bufs.add(t._buf)

  def add_grad(t: Tensor, g: UOp) -> None:
    if t in grads:
      grads[t] = UOp(Ops.ADD, t.dtype, (grads[t], g))
    else:
      grads[t] = g

  for t in reversed(topo):
    if t not in grads:
      continue
    if not t._parents:
      continue
    g = grads[t]
    u = t._uop
    # Match each parent Tensor to u.src slot
    vjp = t._vjp(g) if getattr(t, "_vjp", None) is not None else _vjp_uop(u, g)   # Tensor._with_vjp
    for p, pg in zip(t._parents, vjp):
      if pg is not None and p.requires_grad:
        add_grad(p, pg)

  # 3. Collect leaf gradients, batch-realize them together for fusion, and accumulate into .grad
  leaves = [t for t in topo if not t._parents and t.requires_grad and t in grads]
  if not leaves:
    return

  grad_uops: list[UOp] = []
  for leaf in leaves:
    g = grads[leaf]
    if leaf.grad is not None:
      g = UOp(Ops.ADD, leaf.dtype, (leaf.grad._uop, g))
      leaf_bufs.update(leaf.grad._live_bufs)
      if leaf.grad._buf is not None:
        leaf_bufs.add(leaf.grad._buf)
    grad_uops.append(g)

  # Temporarily hold strong refs to all referenced buffers during realization
  _keep = list(leaf_bufs)
  # The gradients compute the whole forward pass.  Realize the loss in the same batch and keep its buffer: a later
  # loss.realize() / .item() would otherwise run the forward a second time (a third of a GPT-2 training step).
  with_loss = loss._buf is None
  realized = realize_uops(grad_uops + ([loss._uop] if with_loss else []), device=loss.device)
  for leaf, gu in zip(leaves, grad_uops):
    buf = realized[gu]
    leaf.grad = Tensor._from_buf(buf, leaf.shape, leaf.device, requires_grad=False)
  if with_loss:
    from uc.schedule import make_leaf_uop
    buf = realized[loss._uop]
    loss._uop, loss._buf, loss._live_bufs = make_leaf_uop(buf, loss.shape), buf, frozenset((buf,))
  del _keep
