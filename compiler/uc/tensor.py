"""Week 6: Lazy PyTorch-flavoured Tensor front end (docs/tensor-api.md).

Every method builds Stage 1 UOps; nothing runs until `.realize()`, `.numpy()`, `.item()`, or `.tolist()`.
"""
from __future__ import annotations
from contextlib import contextmanager
import math
import os
import numpy as np
from uc.autodiff import backward as _backward
from uc.dtype import DType, dtypes
from uc.errors import CompileError
from uc.parse import shape_of
from uc.runtime import backend_for
from uc.schedule import Buffer, make_leaf_uop, np_storage_dtype, normalize_device, realize_uops
from uc.symbolic import f32_to_bf16
from uc.uop import Ops, UOp

_rng = np.random.default_rng(0)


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


def _normalize_axes(axis, ndim: int) -> tuple[int, ...]:
  if axis is None:
    return tuple(range(ndim))
  if isinstance(axis, int):
    a = axis + ndim if axis < 0 else axis
    if not 0 <= a < ndim:
      raise ValueError(f"axis {axis} out of range for ndim={ndim}")
    return (a,)
  out = []
  for ax in axis:
    a = ax + ndim if ax < 0 else ax
    if not 0 <= a < ndim:
      raise ValueError(f"axis {ax} out of range for ndim={ndim}")
    out.append(a)
  return tuple(sorted(set(out)))


def _to_storage(data, dtype: DType) -> np.ndarray:
  """Host array in `dtype`'s storage format.  For bf16, uint16 data is raw bits and anything else is values."""
  if dtype == dtypes.bf16:
    arr = np.asarray(data)
    if arr.dtype == np.uint16:
      return arr
    bits = np.asarray(arr, dtype=np.float32).view(np.uint32).astype(np.uint64)
    out = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)       # round to nearest even
    return np.where(np.isnan(np.asarray(arr, dtype=np.float32)), np.uint16(0x7FC0), out)
  return np.asarray(data, dtype=np_storage_dtype(dtype))


def _value_dtype(dtype: DType):
  """numpy dtype to build constant fills in, before _to_storage."""
  return np.float32 if dtype == dtypes.bf16 else dtype.np


def _const_uop(dtype: DType, v) -> UOp:
  if dtype == dtypes.bf16:                     # a bf16 CONST holds raw bits
    return UOp.const(dtype, f32_to_bf16(float(v)))
  return UOp.const(dtype, v)


def _infer_dtype_from_data(data) -> DType:
  if isinstance(data, np.ndarray):
    return dtypes.from_np(data.dtype)
  if isinstance(data, bool):
    return dtypes.bool
  if isinstance(data, int):
    return dtypes.i32
  if isinstance(data, float):
    return dtypes.f32
  arr = np.asarray(data)
  if arr.dtype == np.int64:
    return dtypes.i32
  if arr.dtype == np.float64:
    return dtypes.f32
  return dtypes.from_np(arr.dtype)


def _uop_expand_to(u: UOp, target: tuple[int, ...]) -> UOp:
  xs = shape_of(u)
  if xs == target:
    return u
  if xs == ():
    return UOp(Ops.EXPAND, u.dtype, (u,), target)
  if len(xs) < len(target):
    u = UOp(Ops.RESHAPE, u.dtype, (u,), (1,) * (len(target) - len(xs)) + xs)
    xs = shape_of(u)
  if xs == target:
    return u
  return UOp(Ops.EXPAND, u.dtype, (u,), target)


CUSTOM_VJP = os.environ.get("UC_CUSTOM_VJP", "1") != "0"      # Tensor._with_vjp; 0: autodiff through the pieces


class Tensor:
  training: bool = False
  _grad_enabled: bool = True
  _autocast: DType | None = None       # Tensor.autocast(dtypes.bf16): matmuls and attention in bf16, see autocast()
  __hash__ = object.__hash__

  def __init__(self, data, dtype: DType | None = None, device: str | None = None, requires_grad: bool = False):
    self._placement = None
    self._shards = None
    self._logical_shape = None
    self._logical_dtype = None
    self._multi_vjp = None
    if isinstance(data, Tensor):
      if data._placement is not None:
        t = data if dtype is None or data.dtype == dtype else data.cast(dtype)
        self._uop = None
        self._buf = None
        self._live_bufs = frozenset()
        self._placement = t._placement
        self._shards = t._shards
        self._logical_shape = t._logical_shape
        self._logical_dtype = t._logical_dtype
        self._device = t._device
        self._parents = ()
        self.requires_grad = bool(requires_grad)
        self.grad = None
        return
      t = data if dtype is None or data.dtype == dtype else data.cast(dtype)
      if device is not None and normalize_device(device) != normalize_device(t._device):
        t = t.to(device)
      self._uop = t._uop
      self._buf = t._buf
      self._live_bufs = t._live_bufs
      self._device = device if device is not None else t._device
      self._parents = ()
      self.requires_grad = bool(requires_grad)
      self.grad = None
      return

    dev = device or os.environ.get("UC_DEVICE") or "CPU"
    if dtype is None:
      dtype = _infer_dtype_from_data(data)
    arr = _to_storage(data, dtype)
    buf = Buffer.from_numpy(arr, dtype, dev)
    self._uop = make_leaf_uop(buf, tuple(arr.shape))
    self._buf: Buffer | None = buf
    self._live_bufs: frozenset[Buffer] = frozenset((buf,))
    self._device: str = dev
    self._parents: tuple[Tensor, ...] = ()
    self.requires_grad: bool = bool(requires_grad)
    self.grad: Tensor | None = None

  @classmethod
  def _from_uop(cls, uop: UOp, parents: tuple[Tensor, ...], device: str) -> Tensor:
    self = object.__new__(cls)
    self._uop = uop
    self._buf = None
    self._placement = None
    self._shards = None
    self._logical_shape = None
    self._logical_dtype = None
    self._multi_vjp = None
    live: set[Buffer] = set()
    for p in parents:
      if p._buf is not None:
        live.add(p._buf)
      live.update(p._live_bufs)
    self._live_bufs = frozenset(live)
    self._device = device
    need_grad = cls._grad_enabled and any(p.requires_grad for p in parents)
    self._parents = parents if need_grad else ()
    self.requires_grad = need_grad
    self.grad = None
    return self

  @classmethod
  def _from_buf(cls, buf: Buffer, shape: tuple[int, ...], device: str, requires_grad: bool = False) -> Tensor:
    self = object.__new__(cls)
    self._uop = make_leaf_uop(buf, tuple(shape))
    self._buf = buf
    self._live_bufs = frozenset((buf,))
    self._placement = None
    self._shards = None
    self._logical_shape = None
    self._logical_dtype = None
    self._multi_vjp = None
    self._device = device
    self._parents = ()
    self.requires_grad = bool(requires_grad)
    self.grad = None
    return self

  # ------------------------------------------------------------------ context / seed
  @classmethod
  @contextmanager
  def no_grad(cls):
    prev = cls._grad_enabled
    cls._grad_enabled = False
    try:
      yield
    finally:
      cls._grad_enabled = prev

  @classmethod
  @contextmanager
  def autocast(cls, dtype: DType = dtypes.bf16):
    """Mixed precision, with PyTorch's autocast rules: inside the block matmuls and attention cast float operands to
    `dtype` (tensor cores, f32 accumulation) and return `dtype`; an op mixing `dtype` with f32 promotes to f32.  So
    weights stay f32 masters, layernorm, GELU, the residual stream and the loss stay f32, and the backward pass
    runs the same matmuls in `dtype` (the CAST rule turns gradients back to f32 at the weights)."""
    if dtype not in (dtypes.bf16, dtypes.f16):
      raise ValueError(f"autocast to {dtype}: only bf16 and f16")
    prev = cls._autocast
    cls._autocast = dtype
    try:
      yield
    finally:
      cls._autocast = prev

  @staticmethod
  def manual_seed(seed: int) -> None:
    global _rng
    _rng = np.random.default_rng(int(seed))

  # ------------------------------------------------------------------ creation
  @classmethod
  def zeros(cls, *shape, dtype: DType = dtypes.f32, device: str | None = None, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
      shape = tuple(shape[0])
    return cls(np.zeros(shape, dtype=_value_dtype(dtype)), dtype=dtype, device=device, requires_grad=requires_grad)

  @classmethod
  def ones(cls, *shape, dtype: DType = dtypes.f32, device: str | None = None, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
      shape = tuple(shape[0])
    return cls(np.ones(shape, dtype=_value_dtype(dtype)), dtype=dtype, device=device, requires_grad=requires_grad)

  @classmethod
  def full(cls, shape, value, dtype: DType | None = None, device: str | None = None, requires_grad: bool = False) -> Tensor:
    if dtype is None:
      dtype = _infer_dtype_from_data(value)
    return cls(np.full(shape, value, dtype=_value_dtype(dtype)), dtype=dtype, device=device, requires_grad=requires_grad)

  @classmethod
  def empty(cls, *shape, dtype: DType = dtypes.f32, device: str | None = None, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
      shape = tuple(shape[0])
    return cls(np.zeros(shape, dtype=_value_dtype(dtype)), dtype=dtype, device=device, requires_grad=requires_grad)

  @classmethod
  def arange(cls, start, stop=None, step=1, dtype: DType | None = None, device: str | None = None) -> Tensor:
    if stop is None:
      start, stop = 0, start
    if dtype is None:
      dtype = dtypes.i32 if all(isinstance(x, int) for x in (start, stop, step)) else dtypes.f32
    return cls(np.arange(start, stop, step, dtype=_value_dtype(dtype)), dtype=dtype, device=device)

  @classmethod
  def iota(cls, shape: tuple, axis: int, device: str | None = None) -> Tensor:
    """i32 tensor whose value is the index along `axis`: arange without a buffer (it lowers to the loop index)."""
    from uc.schedule import normalize_device
    return cls._from_uop(UOp(Ops.IOTA, dtypes.i32, (), (tuple(shape), axis % len(shape))), (), normalize_device(device))

  @classmethod
  def eye(cls, n: int, dtype: DType = dtypes.f32, device: str | None = None) -> Tensor:
    return cls(np.eye(n, dtype=_value_dtype(dtype)), dtype=dtype, device=device)

  @classmethod
  def rand(cls, *shape, dtype: DType = dtypes.f32, device: str | None = None, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
      shape = tuple(shape[0])
    return cls(_rng.random(shape, dtype=np.float32), dtype=dtype, device=device, requires_grad=requires_grad)

  @classmethod
  def randn(cls, *shape, dtype: DType = dtypes.f32, device: str | None = None, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
      shape = tuple(shape[0])
    return cls(_rng.standard_normal(shape, dtype=np.float32), dtype=dtype, device=device, requires_grad=requires_grad)

  @classmethod
  def uniform(cls, *shape, low: float = 0.0, high: float = 1.0, dtype: DType = dtypes.f32,
              device: str | None = None, requires_grad: bool = False) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
      shape = tuple(shape[0])
    arr = _rng.uniform(low, high, shape).astype(np.float32)
    return cls(arr, dtype=dtype, device=device, requires_grad=requires_grad)

  # ------------------------------------------------------------------ properties
  @property
  def shape(self) -> tuple[int, ...]:
    return self._logical_shape if self._placement is not None else shape_of(self._uop)

  @property
  def dtype(self) -> DType:
    return self._logical_dtype if self._placement is not None else self._uop.dtype

  @property
  def device(self):
    return self._device

  @property
  def ndim(self) -> int:
    return len(self.shape)

  @property
  def T(self) -> Tensor:
    return self.transpose()

  def numel(self) -> int:
    return math.prod(self.shape)

  def shard(self, devices: tuple[str, ...], axis: int | None = None) -> Tensor:
    from uc.multi import shard_tensor
    return shard_tensor(self, devices, axis)

  def realize(self) -> Tensor:
    if self._placement is not None:
      from uc.multi import realize_multi
      realize_multi(self)
      return self
    if self._buf is not None:
      return self
    res = realize_uops([self._uop], device=self._device)
    buf = res[self._uop]
    self._uop = make_leaf_uop(buf, self.shape)
    self._buf = buf
    self._live_bufs = frozenset((buf,))
    return self

  def numpy(self) -> np.ndarray:
    if self._placement is not None:
      from uc.multi import numpy_multi
      return numpy_multi(self)
    self.realize()
    assert self._buf is not None
    out = self._buf.host()[:self.numel()].reshape(self.shape).copy()
    if self.dtype == dtypes.bf16:
      return (out.astype(np.uint32) << 16).view(np.float32)
    return out

  def item(self):
    if self.numel() != 1:
      raise ValueError(f"item() requires 1 element, got shape {self.shape}")
    return self.numpy().reshape(()).item()

  def tolist(self):
    return self.numpy().tolist()

  def to(self, device: str) -> Tensor:
    if self._placement is not None:
      from uc.multi import _gather_to_single
      return _gather_to_single(self, device)
    if normalize_device(device) == normalize_device(self._device):
      return self
    self.realize()
    raw = self._buf.host()[:self.numel()].reshape(self.shape).copy()       # storage bits: exact for every dtype
    return Tensor(raw, dtype=self.dtype, device=device, requires_grad=self.requires_grad)

  def cast(self, dtype: DType) -> Tensor:
    if self._placement is not None:
      from uc.multi import multi_cast
      return multi_cast(self, dtype)
    if self.dtype == dtype:
      return self
    return Tensor._from_uop(UOp(Ops.CAST, dtype, (self._uop,)), (self,), self._device)

  def contiguous(self) -> Tensor:
    if self._placement is not None:
      from uc.multi import multi_contiguous
      return multi_contiguous(self)
    return Tensor._from_uop(UOp(Ops.CONTIGUOUS, self.dtype, (self._uop,)), (self,), self._device)

  def detach(self) -> Tensor:
    if self._placement is not None:
      from uc.multi import _make_sharded
      return _make_sharded(self._shards, self._placement, self.shape, self.dtype, parents=(), requires_grad=False)
    t = Tensor._from_uop(UOp(Ops.DETACH, self.dtype, (self._uop,)), (), self._device)
    t.requires_grad = False
    t._parents = ()
    t._live_bufs = self._live_bufs
    t._buf = self._buf
    return t

  def assign(self, other) -> Tensor:
    """Versioned in-place overwrite: previously built lazy graphs keep seeing the old Buffer."""
    if self._placement is not None:
      from uc.multi import assign_multi
      other_t = other if isinstance(other, Tensor) else Tensor(other, dtype=self.dtype, device=self._device[0])
      assign_multi(self, other_t)
      return self
    other_t = other if isinstance(other, Tensor) else Tensor(other, dtype=self.dtype, device=self._device)
    if other_t.shape != self.shape:
      raise ValueError(f"assign shape mismatch: {self.shape} vs {other_t.shape}")
    if other_t.dtype != self.dtype:
      raise ValueError(f"assign dtype mismatch: {self.dtype} vs {other_t.dtype}")
    other_t.realize()
    assert other_t._buf is not None
    # Point self at the new Buffer; existing lazy tensors keep their strong ref to the old Buffer.
    # The device follows the Buffer: load_state_dict assigns CUDA weights into a model built on the CPU.
    self._buf = other_t._buf
    self._device = other_t._device
    self._uop = make_leaf_uop(other_t._buf, self.shape)
    self._live_bufs = frozenset((other_t._buf,))
    self._parents = ()
    return self

  def uir(self) -> str:
    if self._placement is not None:
      return f"Multi({self._placement}, shards=[{', '.join(s.uir() for s in self._shards)}])"
    return self._uop.render()

  def backward(self) -> None:
    _backward(self)

  # ------------------------------------------------------------------ coercion & broadcast helpers
  def _coerce(self, other) -> Tensor:
    if isinstance(other, Tensor):
      return other
    dev = self._device[0] if isinstance(self._device, tuple) else self._device
    if isinstance(other, bool):
      return Tensor._from_uop(UOp.const(dtypes.bool, other), (), dev)
    if isinstance(other, (int, float, np.integer, np.floating)):
      dt = self.dtype if self.dtype.is_float or isinstance(other, (float, np.floating)) else dtypes.i32
      return Tensor._from_uop(_const_uop(dt, other), (), dev)
    return Tensor(other, device=dev)

  def _broadcast_to(self, target: tuple[int, ...]) -> Tensor:
    """Broadcast self to target shape using Tensor ops so autograd tracks EXPAND/RESHAPE 1-to-1."""
    if self._placement is not None:
      from uc.multi import _broadcast_multi
      return _broadcast_multi(self, target)
    if self.shape == target:
      return self
    if self.shape == ():
      return Tensor._from_uop(UOp(Ops.EXPAND, self.dtype, (self._uop,), target), (self,), self._device)
    cur = self
    if cur.ndim < len(target):
      cur = cur.reshape(*((1,) * (len(target) - cur.ndim) + cur.shape))
    return cur.expand(*target)

  def _binop(self, other, op: Ops, out_dt: DType | None = None, reverse: bool = False) -> Tensor:
    o = self._coerce(other)
    a, b = (o, self) if reverse else (self, o)
    if a._placement is not None or b._placement is not None:
      from uc.multi import multi_binop
      return multi_binop(a, b, op, out_dt=out_dt)
    if a.dtype != b.dtype and Tensor._autocast is not None and {a.dtype, b.dtype} == {Tensor._autocast, dtypes.f32}:
      a, b = a.cast(dtypes.f32), b.cast(dtypes.f32)          # autocast promotion: bf16 op f32 -> f32 (exact)
    if a.dtype != b.dtype:
      raise CompileError(f"{op.name}: dtype mismatch {a.dtype} vs {b.dtype}")
    out_s = _broadcast_shape(a.shape, b.shape)
    ab = a._broadcast_to(out_s)
    bb = b._broadcast_to(out_s)
    dt = out_dt if out_dt is not None else a.dtype
    return Tensor._from_uop(UOp(op, dt, (ab._uop, bb._uop)), (ab, bb), self._device)

  def _unary(self, op: Ops) -> Tensor:
    if self._placement is not None:
      from uc.multi import multi_unary
      return multi_unary(self, op)
    return Tensor._from_uop(UOp(op, self.dtype, (self._uop,)), (self,), self._device)

  # ------------------------------------------------------------------ elementwise
  def __add__(self, other): return self._binop(other, Ops.ADD)
  def __radd__(self, other): return self._binop(other, Ops.ADD, reverse=True)
  def __sub__(self, other): return self._binop(other, Ops.SUB)
  def __rsub__(self, other): return self._binop(other, Ops.SUB, reverse=True)
  def __mul__(self, other): return self._binop(other, Ops.MUL)
  def __rmul__(self, other): return self._binop(other, Ops.MUL, reverse=True)

  def __truediv__(self, other):
    o = self._coerce(other)
    if not self.dtype.is_float or not o.dtype.is_float:
      raise TypeError(f"true division requires float tensors, got {self.dtype} / {o.dtype}")
    return self._binop(o, Ops.DIV)

  def __rtruediv__(self, other):
    o = self._coerce(other)
    if not self.dtype.is_float or not o.dtype.is_float:
      raise TypeError(f"true division requires float tensors, got {o.dtype} / {self.dtype}")
    return self._binop(o, Ops.DIV, reverse=True)

  def __mod__(self, other): return self._binop(other, Ops.MOD)
  def __rmod__(self, other): return self._binop(other, Ops.MOD, reverse=True)
  def __neg__(self): return self._unary(Ops.NEG)
  def neg(self): return self._unary(Ops.NEG)

  def __pow__(self, k):
    if isinstance(k, int) and not isinstance(k, bool):
      if k == 0:
        return Tensor.ones(*self.shape, dtype=self.dtype, device=self._device)
      if k == 1:
        return self
      if k < 0:
        return self.reciprocal() ** (-k)
      # Binary exponentiation preserves negative bases cleanly!
      res = None
      base = self
      n = k
      while n > 0:
        if n & 1:
          res = base if res is None else res * base
        n >>= 1
        if n > 0:
          base = base * base
      return res
    return (self.log() * float(k)).exp()

  def maximum(self, other): return self._binop(other, Ops.MAX)
  def minimum(self, other): return self._binop(other, Ops.MIN)

  def __lt__(self, other): return self._binop(other, Ops.CMPLT, out_dt=dtypes.bool)
  def __gt__(self, other): return self._binop(other, Ops.CMPLT, out_dt=dtypes.bool, reverse=True)
  def __le__(self, other): return (self > other).logical_not()
  def __ge__(self, other): return (self < other).logical_not()
  def __eq__(self, other): return self._binop(other, Ops.CMPEQ, out_dt=dtypes.bool)
  def __ne__(self, other): return self._binop(other, Ops.CMPNE, out_dt=dtypes.bool)

  def logical_not(self): return self._unary(Ops.NOT)

  def where(self, a, b) -> Tensor:
    dev = self._device[0] if isinstance(self._device, tuple) else self._device
    if isinstance(a, Tensor):
      ta = a
      tb = a._coerce(b)
    elif isinstance(b, Tensor):
      tb = b
      ta = b._coerce(a)
    else:
      dt = _infer_dtype_from_data(a) if not (isinstance(b, (float, np.floating)) and not isinstance(a, (float, np.floating))) else _infer_dtype_from_data(b)
      ta = Tensor._from_uop(UOp.const(dt, a), (), dev)
      tb = Tensor._from_uop(UOp.const(dt, b), (), dev)
    if self._placement is not None or ta._placement is not None or tb._placement is not None:
      from uc.multi import multi_where
      return multi_where(self, ta, tb)
    if ta.dtype != tb.dtype:
      raise CompileError(f"where: dtype mismatch {ta.dtype} vs {tb.dtype}")
    out_s = _broadcast_shape(_broadcast_shape(self.shape, ta.shape), tb.shape)
    cb = self._broadcast_to(out_s)
    ab = ta._broadcast_to(out_s)
    bb = tb._broadcast_to(out_s)
    return Tensor._from_uop(UOp(Ops.WHERE, ta.dtype, (cb._uop, ab._uop, bb._uop)), (cb, ab, bb), self._device)

  def exp2(self): return self._unary(Ops.EXP2)
  def log2(self): return self._unary(Ops.LOG2)
  def sqrt(self): return self._unary(Ops.SQRT)
  def sin(self): return self._unary(Ops.SIN)
  def reciprocal(self): return self._unary(Ops.RECIP)
  def exp(self): return (self * (1.0 / math.log(2.0))).exp2()
  def log(self): return self.log2() * math.log(2.0)
  def rsqrt(self): return self.sqrt().reciprocal()
  def cos(self): return (self + (math.pi / 2.0)).sin()
  def abs(self): return (self < 0.0).where(-self, self) if self.dtype.is_float else (self < 0).where(-self, self)
  def relu(self): return (self > (0.0 if self.dtype.is_float else 0)).where(self, 0.0 if self.dtype.is_float else 0)
  def _with_vjp(self, fwd, dfdx) -> Tensor:
    """fwd(x) with the gradient g * dfdx(x, y) (y = fwd's output) instead of autodiff through fwd's pieces: both
    are built from self without gradient tracking, and the result's one parent is self.  The pieces' own chain
    rule is exact too, but long: GELU's through the overflow-safe tanh was ~80 instructions an element on the GPU,
    enough to make its backward kernel compute-bound."""
    if self._placement is not None or not (Tensor._grad_enabled and self.requires_grad) or not CUSTOM_VJP:
      return fwd(self)
    with Tensor.no_grad():
      y = fwd(self)
      d = dfdx(self, y)
    out = Tensor._from_uop(y._uop, (self,), self._device)
    du = d._uop
    out._vjp = lambda g: (UOp(Ops.MUL, du.dtype, (g, du)),)
    return out
  def _sigmoid(self):
    # from z = e^-|x| in (0, 1]: 1 / (1 + e^-x) overflows to inf for x < -88, and its gradient to 0 * inf = nan
    z = (-self.abs()).exp()
    r = (1.0 + z).reciprocal()
    return (self < 0.0).where(z * r, r)
  def sigmoid(self): return self._with_vjp(Tensor._sigmoid, lambda x, y: y * (1.0 - y))
  def _tanh(self):
    # 2 sigmoid(2x) - 1: (e^2x - 1) / (e^2x + 1) is inf / inf = nan once e^2x overflows (x > 44)
    return 2.0 * (2.0 * self)._sigmoid() - 1.0
  def tanh(self): return self._with_vjp(Tensor._tanh, lambda x, y: 1.0 - y * y)
  def silu(self): return self * self.sigmoid()
  _GELU_C, _GELU_K = math.sqrt(2.0 / math.pi), 0.044715
  def _gelu(self):
    # tanh approximation (GPT-2): 0.5 x (1 + tanh(u)), u = c (x + k x^3), computed as x sigmoid(2u) -- the same
    # function (0.5 (1 + tanh u) = sigmoid 2u) in fewer operations, and without 1 + tanh(u) cancelling for x < 0
    c, k = Tensor._GELU_C, Tensor._GELU_K
    return self * ((2.0 * c) * (self + k * (self * self * self)))._sigmoid()
  @staticmethod
  def _gelu_grad(x, y):
    # PyTorch's GeluBackward (tanh): 0.5 (1 + t) + 0.5 x (1 - t^2) c (1 + 3 k x^2), t = tanh(u); with s = sigmoid(2u),
    # 0.5 (1 + t) = s and 1 - t^2 = 4 s (1 - s): s (1 + 2 x (1 - s) c (1 + 3 k x^2))
    c, k = Tensor._GELU_C, Tensor._GELU_K
    x2 = x * x
    s = ((2.0 * c) * (x + k * (x2 * x)))._sigmoid()
    return s * (1.0 + (2.0 * c) * x * (1.0 - s) * (1.0 + (3.0 * k) * x2))
  def gelu(self): return self._with_vjp(Tensor._gelu, Tensor._gelu_grad)
  def clip(self, lo, hi): return self.maximum(lo).minimum(hi)

  # ------------------------------------------------------------------ reductions
  def _reduce(self, rop: str, axis=None, keepdim: bool = False) -> Tensor:
    axes = _normalize_axes(axis, self.ndim)
    if not axes:
      return self
    if self._placement is not None:
      from uc.multi import multi_reduce
      return multi_reduce(self, rop, axes, keepdim)
    out = Tensor._from_uop(UOp(Ops.REDUCE, self.dtype, (self._uop,), (rop, axes)), (self,), self._device)
    if keepdim:
      aset = set(axes)
      ks = tuple(1 if i in aset else d for i, d in enumerate(self.shape))
      out = out.reshape(ks)
    return out

  def sum(self, axis=None, keepdim: bool = False) -> Tensor: return self._reduce("add", axis, keepdim)
  def max(self, axis=None, keepdim: bool = False) -> Tensor: return self._reduce("max", axis, keepdim)
  def min(self, axis=None, keepdim: bool = False) -> Tensor: return self._reduce("min", axis, keepdim)

  def mean(self, axis=None, keepdim: bool = False) -> Tensor:
    axes = _normalize_axes(axis, self.ndim)
    n = math.prod(self.shape[a] for a in axes)
    return self._reduce("add", axis, keepdim) / float(n)

  def var(self, axis=None, keepdim: bool = False) -> Tensor:
    m = self.mean(axis=axis, keepdim=True)
    d = self - m
    return (d * d).mean(axis=axis, keepdim=keepdim)

  def argmax(self, axis: int = -1) -> Tensor:
    a = axis + self.ndim if axis < 0 else axis
    d = self.shape[a]
    m = self.max(axis=a, keepdim=True)
    is_max = (self == m)
    idx_shape = tuple(d if i == a else 1 for i in range(self.ndim))
    idxs = Tensor.arange(d, dtype=dtypes.i32, device=self._device).reshape(idx_shape).expand(self.shape)
    big = Tensor.full(self.shape, d, dtype=dtypes.i32, device=self._device)
    return is_max.where(idxs, big).min(axis=a)

  # The max only keeps exp() in range: these functions do not depend on it, so it is detached.  Differentiating
  # through it adds a term that is zero in exact arithmetic and costs passes over the input (the argmax one-hot).
  def logsumexp(self, axis: int = -1) -> Tensor:
    m = self.max(axis=axis, keepdim=True).detach()
    return m.squeeze(axis) + (self - m).exp().sum(axis=axis).log()

  def softmax(self, axis: int = -1) -> Tensor:
    m = self.max(axis=axis, keepdim=True).detach()
    e = (self - m).exp()
    return e * e.sum(axis=axis, keepdim=True).reciprocal()

  def log_softmax(self, axis: int = -1) -> Tensor:
    m = self.max(axis=axis, keepdim=True).detach()
    shifted = self - m
    return shifted - shifted.exp().sum(axis=axis, keepdim=True).log()

  # ------------------------------------------------------------------ movement ops
  def reshape(self, *shape) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
      shape = tuple(shape[0])
    total = self.numel()
    neg_idx = None
    prod = 1
    out = []
    for i, s in enumerate(shape):
      if s == -1:
        if neg_idx is not None:
          raise ValueError("reshape: only one -1 allowed")
        neg_idx = i
        out.append(0)
      else:
        out.append(int(s))
        prod *= int(s)
    if neg_idx is not None:
      if prod == 0 or total % prod != 0:
        raise ValueError(f"cannot reshape {self.shape} to {shape}")
      out[neg_idx] = total // prod
    target = tuple(out)
    if target == self.shape:
      return self
    if math.prod(target) != total:
      raise ValueError(f"cannot reshape {self.shape} to {target}")
    if self._placement is not None:
      from uc.multi import multi_reshape
      return multi_reshape(self, target)
    return Tensor._from_uop(UOp(Ops.RESHAPE, self.dtype, (self._uop,), target), (self,), self._device)

  def permute(self, *order) -> Tensor:
    if len(order) == 1 and isinstance(order[0], (tuple, list)):
      order = tuple(order[0])
    perm = tuple(int(p) for p in order)
    if perm == tuple(range(self.ndim)):
      return self
    if self._placement is not None:
      from uc.multi import multi_permute
      return multi_permute(self, perm)
    return Tensor._from_uop(UOp(Ops.PERMUTE, self.dtype, (self._uop,), perm), (self,), self._device)

  def expand(self, *shape) -> Tensor:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
      shape = tuple(shape[0])
    xs = self.shape
    target = tuple(xs[i] if s == -1 else int(s) for i, s in enumerate(shape))
    if target == xs:
      return self
    if self._placement is not None:
      from uc.multi import multi_expand
      return multi_expand(self, target)
    return Tensor._from_uop(UOp(Ops.EXPAND, self.dtype, (self._uop,), target), (self,), self._device)

  def pad(self, padding) -> Tensor:
    pairs = tuple((int(b), int(e)) for b, e in padding)
    if len(pairs) != self.ndim:
      raise ValueError(f"pad: need {self.ndim} pairs, got {len(pairs)}")
    if any(b < 0 or e < 0 for b, e in pairs):
      raise ValueError(f"pad: negative padding {pairs}")
    if all(b == 0 and e == 0 for b, e in pairs):
      return self
    if self._placement is not None:
      from uc.multi import multi_pad
      return multi_pad(self, pairs)
    return Tensor._from_uop(UOp(Ops.PAD, self.dtype, (self._uop,), pairs), (self,), self._device)

  def shrink(self, arg) -> Tensor:
    pairs = tuple((int(s), int(e)) for s, e in arg)
    if len(pairs) != self.ndim:
      raise ValueError(f"shrink: need {self.ndim} pairs, got {len(pairs)}")
    if all(s == 0 and e == d for (s, e), d in zip(pairs, self.shape)):
      return self
    if self._placement is not None:
      from uc.multi import multi_shrink
      return multi_shrink(self, pairs)
    return Tensor._from_uop(UOp(Ops.SHRINK, self.dtype, (self._uop,), pairs), (self,), self._device)

  def flip(self, *axes) -> Tensor:
    if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
      axes = tuple(axes[0])
    norm = tuple(sorted(set(a + self.ndim if a < 0 else a for a in axes)))
    if not norm:
      return self
    if self._placement is not None:
      from uc.multi import multi_flip
      return multi_flip(self, norm)
    return Tensor._from_uop(UOp(Ops.FLIP, self.dtype, (self._uop,), norm), (self,), self._device)

  def transpose(self, a: int = -2, b: int = -1) -> Tensor:
    if self.ndim < 2:
      return self
    ax = a + self.ndim if a < 0 else a
    bx = b + self.ndim if b < 0 else b
    p = list(range(self.ndim))
    p[ax], p[bx] = p[bx], p[ax]
    return self.permute(*p)

  def flatten(self, start_dim: int = 0) -> Tensor:
    s = start_dim + self.ndim if start_dim < 0 else start_dim
    return self.reshape(*self.shape[:s], -1)

  def unsqueeze(self, dim: int) -> Tensor:
    d = dim + self.ndim + 1 if dim < 0 else dim
    return self.reshape(*self.shape[:d], 1, *self.shape[d:])

  def squeeze(self, dim: int | None = None) -> Tensor:
    if dim is None:
      return self.reshape(*[d for d in self.shape if d != 1]) if any(d == 1 for d in self.shape) else self
    d = dim + self.ndim if dim < 0 else dim
    if self.shape[d] != 1:
      raise ValueError(f"cannot squeeze dim {dim} of size {self.shape[d]}")
    return self.reshape(*self.shape[:d], *self.shape[d + 1:])

  def gather(self, idx: Tensor, axis: int = 0) -> Tensor:
    if self._placement is not None or idx._placement is not None:
      from uc.multi import multi_gather
      return multi_gather(self, idx, axis)
    a = axis + self.ndim if axis < 0 else axis
    return Tensor._from_uop(UOp(Ops.GATHER, self.dtype, (self._uop, idx._uop), a), (self, idx), self._device)

  def __getitem__(self, key) -> Tensor:
    if not isinstance(key, tuple):
      key = (key,)
    # Expand Ellipsis
    n_ell = sum(1 for k in key if k is Ellipsis)
    if n_ell > 1:
      raise IndexError("only one Ellipsis allowed")
    non_none = sum(1 for k in key if k is not None and k is not Ellipsis)
    expanded = []
    for k in key:
      if k is Ellipsis:
        expanded.extend([slice(None)] * (self.ndim - non_none))
      else:
        expanded.append(k)
    while sum(1 for k in expanded if k is not None) < self.ndim:
      expanded.append(slice(None))

    cur = self
    shrink_arg = []
    squeeze_axes = []
    unsqueeze_axes = []
    gather_ops = []
    axis = 0
    for k in expanded:
      if k is None:
        unsqueeze_axes.append(axis)
        continue
      d = cur.shape[axis]
      if isinstance(k, int):
        idx = k + d if k < 0 else k
        if not 0 <= idx < d:
          raise IndexError(f"index {k} out of bounds for axis {axis} with size {d}")
        shrink_arg.append((idx, idx + 1))
        squeeze_axes.append(axis)
        axis += 1
      elif isinstance(k, slice):
        s, e, step = k.indices(d)
        if step != 1:
          raise NotImplementedError("only slice step=1 is supported")
        shrink_arg.append((s, e))
        axis += 1
      elif isinstance(k, Tensor):
        shrink_arg.append((0, d))
        gather_ops.append((axis, k))
        axis += 1
      else:
        raise TypeError(f"unsupported index type {type(k)}")

    cur = cur.shrink(shrink_arg)
    # Apply gathers from rightmost to leftmost adjusted? Track shift as rank grows!
    shift = 0
    for ax, idx_t in gather_ops:
      cur = cur.gather(idx_t, axis=ax + shift)
      shift += idx_t.ndim - 1
    # Adjust squeeze axes for any gathers? In practice squeeze axes are before gathers or disjoint.
    for ax in reversed(squeeze_axes):
      # Only squeeze if no gather replaced this axis
      cur = cur.squeeze(ax)
    for ax in unsqueeze_axes:
      cur = cur.unsqueeze(ax)
    return cur

  @classmethod
  def cat(cls, *ts: Tensor, dim: int = 0) -> Tensor:
    if len(ts) == 1 and isinstance(ts[0], (list, tuple)):
      ts = tuple(ts[0])
    if len(ts) == 1:
      return ts[0]
    if any(getattr(t, "_placement", None) is not None for t in ts):
      from uc.multi import multi_cat
      return multi_cat(ts, dim)
    ndim = ts[0].ndim
    d = dim + ndim if dim < 0 else dim
    total = sum(t.shape[d] for t in ts)
    offset = 0
    acc = None
    for t in ts:
      pairs = tuple((offset, total - offset - t.shape[d]) if i == d else (0, 0) for i in range(ndim))
      pt = t.pad(pairs)
      acc = pt if acc is None else acc + pt
      offset += t.shape[d]
    return acc

  @classmethod
  def stack(cls, ts, dim: int = 0) -> Tensor:
    return cls.cat(*[t.unsqueeze(dim) for t in ts], dim=dim)

  def split(self, size: int, dim: int = -1) -> list[Tensor]:
    d = dim + self.ndim if dim < 0 else dim
    total = self.shape[d]
    out = []
    for start in range(0, total, size):
      end = min(start + size, total)
      pairs = tuple((start, end) if i == d else (0, self.shape[i]) for i in range(self.ndim))
      out.append(self.shrink(pairs))
    return out

  # ------------------------------------------------------------------ linalg & NN
  def matmul(self, other: Tensor) -> Tensor:
    if self._placement is not None or other._placement is not None:
      from uc.multi import multi_matmul
      return multi_matmul(self, other)
    a, b = self, other
    if (ac := Tensor._autocast) is not None and a.dtype.is_float and b.dtype.is_float:
      a, b = a.cast(ac), b.cast(ac)
    a_1d = a.ndim == 1
    b_1d = b.ndim == 1
    if a_1d:
      a = a.unsqueeze(0)
    if b_1d:
      b = b.unsqueeze(-1)
    M, K = a.shape[-2], a.shape[-1]
    K2, N = b.shape[-2], b.shape[-1]
    if K != K2:
      raise ValueError(f"matmul shape mismatch: {self.shape} @ {other.shape}")
    batch = _broadcast_shape(a.shape[:-2], b.shape[:-2])
    a_b = (1,) * (len(batch) - len(a.shape[:-2])) + a.shape[:-2]
    b_b = (1,) * (len(batch) - len(b.shape[:-2])) + b.shape[:-2]
    a_exp = a.reshape(*a_b, M, 1, K).expand(*batch, M, N, K)
    b_t = b.transpose(-2, -1)
    b_exp = b_t.reshape(*b_b, 1, N, K).expand(*batch, M, N, K)
    out = (a_exp * b_exp).sum(axis=-1)
    if a_1d and b_1d:
      return out.reshape(())
    if a_1d:
      return out.squeeze(-2)
    if b_1d:
      return out.squeeze(-1)
    return out

  def __matmul__(self, other: Tensor) -> Tensor:
    return self.matmul(other)

  def linear(self, w: Tensor, b: Tensor | None = None) -> Tensor:
    y = self @ w.transpose(-2, -1)
    return y + b if b is not None else y

  def _pool2d(self, kh: int, kw: int, sh: int, sw: int) -> Tensor:
    """Pure movement-op 2D sliding window view: (N, C, H, W) -> (N, C, Hout, Wout, kh, kw)."""
    # Per axis: repeat the input k times, then cut the repeats into rows of length size+1.  Each row starts one element
    # later than the last, so row r, position p holds x[(r*(size+1) + p) % size] = x[r + p]: one load, no mod left.
    N, C, H, W = self.shape
    Hout, Wout = (H - kh) // sh + 1, (W - kw) // sw + 1
    x = self.reshape(N, C, 1, H, 1, W).expand(N, C, kh + 1, H, kw + 1, W).reshape(N, C, (kh + 1) * H, (kw + 1) * W)
    x = x.shrink(((0, N), (0, C), (0, kh * (H + 1)), (0, kw * (W + 1)))).reshape(N, C, kh, H + 1, kw, W + 1)
    x = x.shrink(((0, N), (0, C), (0, kh), (0, (Hout - 1) * sh + 1), (0, kw), (0, (Wout - 1) * sw + 1)))
    if sh > 1 or sw > 1:                         # keep every sh-th / sw-th start
      x = x.pad(((0, 0), (0, 0), (0, 0), (0, sh - 1), (0, 0), (0, sw - 1))).reshape(N, C, kh, Hout, sh, kw, Wout, sw)
      x = x.shrink(((0, N), (0, C), (0, kh), (0, Hout), (0, 1), (0, kw), (0, Wout), (0, 1))).reshape(N, C, kh, Hout, kw, Wout)
    return x.permute(0, 1, 3, 5, 2, 4)

  def conv2d(self, w: Tensor, b: Tensor | None = None, stride: int | tuple[int, int] = 1,
             padding: int | tuple[int, int] = 0) -> Tensor:
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    Cout, Cin, kh, kw = w.shape
    N = self.shape[0]
    x = self if (ph == 0 and pw == 0) else self.pad(((0, 0), (0, 0), (ph, ph), (pw, pw)))
    win = x._pool2d(kh, kw, sh, sw)  # (N, Cin, Hout, Wout, kh, kw)
    Hout, Wout = win.shape[2], win.shape[3]
    # Reshape to (N, Hout, Wout, Cin*kh*kw) @ (Cin*kh*kw, Cout)
    col = win.permute(0, 2, 3, 1, 4, 5).reshape(N * Hout * Wout, Cin * kh * kw)
    wm = w.reshape(Cout, Cin * kh * kw).transpose()
    y = (col @ wm).reshape(N, Hout, Wout, Cout).permute(0, 3, 1, 2)
    if b is not None:
      y = y + b.reshape(1, Cout, 1, 1)
    return y

  def max_pool2d(self, kernel: int | tuple[int, int] = 2, stride: int | tuple[int, int] | None = None,
                 padding: int | tuple[int, int] = 0) -> Tensor:
    kh, kw = (kernel, kernel) if isinstance(kernel, int) else kernel
    sh, sw = (kh, kw) if stride is None else ((stride, stride) if isinstance(stride, int) else stride)
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    x = self
    if ph != 0 or pw != 0:
      # Max-pool padding counts as -inf (NOT 0!)
      ones = Tensor.ones(*self.shape, dtype=dtypes.bool, device=self._device)
      mask = ones.pad(((0, 0), (0, 0), (ph, ph), (pw, pw)))
      xp = self.pad(((0, 0), (0, 0), (ph, ph), (pw, pw)))
      x = mask.where(xp, float("-inf"))
    win = x._pool2d(kh, kw, sh, sw)
    return win.max(axis=(-2, -1))

  def avg_pool2d(self, kernel: int | tuple[int, int], stride: int | tuple[int, int] | None = None) -> Tensor:
    kh, kw = (kernel, kernel) if isinstance(kernel, int) else kernel
    sh, sw = (kh, kw) if stride is None else ((stride, stride) if isinstance(stride, int) else stride)
    win = self._pool2d(kh, kw, sh, sw)
    return win.mean(axis=(-2, -1))

  def layernorm(self, axis: int = -1, eps: float = 1e-5) -> Tensor:
    m = self.mean(axis=axis, keepdim=True)
    d = self - m
    v = (d * d).mean(axis=axis, keepdim=True)
    return d * (v + eps).rsqrt()

  def rmsnorm(self, axis: int = -1, eps: float = 1e-6) -> Tensor:
    return self * ((self * self).mean(axis=axis, keepdim=True) + eps).rsqrt()

  def cross_entropy(self, labels: Tensor) -> Tensor:
    if self._placement is not None or labels._placement is not None:
      from uc.multi import multi_cross_entropy
      return multi_cross_entropy(self, labels)
    # Keep the projection in bf16. Read one target per row and reuse the
    # online max/sum pair directly in the projection gradient.
    if (os.environ.get("UC_VOCAB_CE", "1") == "1" and CUSTOM_VJP and self.dtype == dtypes.f32
        and self.ndim == 2 and self.shape[1] >= 4096 and labels.shape == (self.shape[0],)
        and 0 < self.numel() < 2**31 and labels._placement is None and self._device.startswith("CUDA")):
      n, width = self.shape
      with Tensor.no_grad():
        target = labels.cast(dtypes.i32)
        safe = target.maximum(0).minimum(width - 1)
        valid = safe == target
        pos = Tensor.iota((n,), 0, device=self._device) * width + safe
        selected = self.reshape(-1).gather(pos)
        maximum = self.max(axis=1, keepdim=True)
        numer = (self - maximum).exp()
        denom = numer.sum(axis=1, keepdim=True)
        loss = valid.where(denom.log().reshape(n) - (selected - maximum.reshape(n)), 0.0).mean()
      out = Tensor._from_uop(loss._uop, (self, labels), self._device)
      if out.requires_grad:
        def backward(g):
          with Tensor.no_grad():
            scale = Tensor._from_uop(g, (), self._device) / n
            hit = Tensor.iota((1, width), 1, device=self._device) == target.reshape(n, 1)
            coeff = valid.reshape(n, 1).where(scale / denom, 0.0)
            return ((numer * coeff - hit.where(scale, 0.0))._uop, None)
        out._vjp = backward
      return out
    # logits: (N, C), labels: (N,).  The target's log-probability is picked with a one-hot select, not a gather:
    # its gradient is then elementwise and fuses into the softmax backward, where a gather's is a scatter-add into a
    # zeroed (N, C) buffer (3.3 GB for GPT-2's logits, twice that as UC_DETERMINISTIC's int64 accumulator).
    lsm = self.log_softmax(axis=-1)
    n, C = self.shape
    cols = Tensor.iota((1, C), 1, device=self._device)          # an index, not a buffer
    hit = cols == labels.cast(dtypes.i32).reshape(n, 1)
    picked = hit.where(lsm, 0.0).sum(axis=-1)
    return -picked.mean()

  def _fused_attention_ok(self, k: Tensor, v: Tensor) -> bool:
    """Week 9: one tensor-core kernel with online softmax.  With gradients, autodiff adds three more (uc.autodiff:
    _attention_vjp), which stage more tiles: heads up to ATTENTION_BWD_MAX_DIM wide.  UC_FUSED_ATTN=0 turns it off.
    f32 runs the same kernels on the f32 cores (heads a multiple of 16, up to 64; UC_FUSED_ATTN_F32=0 turns it off)."""
    from uc.opt_gpu import ATTENTION_BWD_MAX_DIM, ATTENTION_MAX_DIM, attention_f32_ok
    ts = (self, k, v)
    if any(t._placement is not None or t.dtype != self.dtype for t in ts):
      return False
    if self.dtype == dtypes.f32:            # f32: the same algorithm on the f32 cores (renderer_cuda._attention_f32)
      dev = normalize_device(self._device)
      return (dev.startswith("CUDA") and os.environ.get("UC_OPT") != "0" and os.environ.get("UC_FUSED_ATTN") != "0"
              and os.environ.get("UC_FUSED_ATTN_F32") != "0" and all(t.numel() for t in ts)
              and attention_f32_ok(self.shape[3], v.shape[3]))
    if self.dtype not in (dtypes.bf16, dtypes.f16):
      return False
    width = max(self.shape[3], v.shape[3])
    if Tensor._grad_enabled and any(t.requires_grad for t in ts) and width > ATTENTION_BWD_MAX_DIM:
      return False
    dev = normalize_device(self._device)
    return (dev.startswith("CUDA") and os.environ.get("UC_OPT") != "0" and os.environ.get("UC_FUSED_ATTN") != "0"
            and all(t.numel() for t in ts) and width <= ATTENTION_MAX_DIM and backend_for(dev).has_tensor_cores(dev))

  def scaled_dot_product_attention(self, k: Tensor, v: Tensor, is_causal: bool = False, *,
                                   window_left: int = -1, query_block_size: int | None = None) -> Tensor:
    """A causal window includes the current token and up to window_left earlier keys.
    Finite windows align the query chunk to the end of the key sequence. -1 keeps the original mask.
    For a finite window, query_block_size=C limits each score tile to C x (window_left + C)
    per head. Autodiff can retain tiles, so the total score volume is O(T * (window_left + C)).
    """
    if type(window_left) is not int or window_left < -1:
      raise ValueError("window_left must be -1 or a nonnegative integer")
    if window_left >= 0 and (not is_causal or self.shape[2] > k.shape[2]):
      raise ValueError("window_left requires causal attention with at least as many keys as queries")
    if query_block_size is not None:
      if type(query_block_size) is not int or query_block_size <= 0 or window_left < 0:
        raise ValueError("query_block_size requires a positive integer and a finite window_left")
      T, Tk = self.shape[2], k.shape[2]
      if query_block_size < T:
        def span(x, lo, hi):
          b, h, _, d = x.shape
          return x.shrink(((0, b), (0, h), (lo, hi), (0, d)))

        # Each local key range ends at the last query's absolute position. The
        # right-aligned mask below handles both the clipped prefix and cached K/V.
        # Overlapping K/V gradients add through the shrink operations' adjoints.
        chunks = []
        for start in range(0, T, query_block_size):
          end = min(start + query_block_size, T)
          lo, hi = max(0, Tk - T + start - window_left), Tk - T + end
          chunks.append(span(self, start, end).scaled_dot_product_attention(
            span(k, lo, hi), span(v, lo, hi), is_causal=True, window_left=window_left))
        return Tensor.cat(*chunks, dim=2)
    if (ac := Tensor._autocast) is not None and all(t.dtype.is_float for t in (self, k, v)):
      self, k, v = self.cast(ac), k.cast(ac), v.cast(ac)
    B, H, T, D = self.shape
    Hk = k.shape[1]
    # Fused kernels only implement full causal masks. Elide a redundant window for equal-length inputs.
    if self.shape[2] == k.shape[2] and window_left >= T - 1:
      window_left = -1
    if window_left < 0 and self._fused_attention_ok(k, v):
      if Tensor._grad_enabled and any(t.requires_grad for t in (self, k, v)) and os.environ.get("UC_ATTN_FWDLSE") != "0":
        # Training: one kernel writes [O | logsumexp] in f32, so the backward does not recompute the statistic.
        E = v.shape[3]
        both = Tensor._from_uop(UOp(Ops.ATTENTION, dtypes.f32, (self._uop, k._uop, v._uop), (bool(is_causal), "fwdlse")),
                                (self, k, v), self._device)
        return both.shrink(((0, B), (0, H), (0, T), (0, E))).cast(self.dtype)
      return Tensor._from_uop(UOp(Ops.ATTENTION, self.dtype, (self._uop, k._uop, v._uop), (bool(is_causal),)), (self, k, v), self._device)
    if Hk != H:
      rep = H // Hk
      Tk = k.shape[2]
      k = k.unsqueeze(2).expand(B, Hk, rep, Tk, D).reshape(B, H, Tk, D)
      v = v.unsqueeze(2).expand(B, Hk, rep, Tk, v.shape[3]).reshape(B, H, Tk, v.shape[3])
    s = (self @ k.transpose(-2, -1)) * (1.0 / math.sqrt(D))
    if is_causal:
      Tk = k.shape[2]
      rows = Tensor.arange(T, dtype=dtypes.i32, device=self._device).reshape(1, 1, T, 1).expand(B, H, T, Tk)
      cols = Tensor.arange(Tk, dtype=dtypes.i32, device=self._device).reshape(1, 1, 1, Tk).expand(B, H, T, Tk)
      if window_left >= 0:
        rows = rows + (Tk - T)
        s = (cols >= rows - min(window_left, Tk)).where(s, float("-inf"))
      mask = (cols <= rows)
      s = mask.where(s, float("-inf"))
    p = s.softmax(axis=-1)
    return p @ v

  def dropout(self, p: float = 0.5) -> Tensor:
    if not Tensor.training or p == 0.0:
      return self
    mask = (Tensor.rand(*self.shape, device=self._device) >= p).cast(self.dtype)
    return self * mask * (1.0 / (1.0 - p))
