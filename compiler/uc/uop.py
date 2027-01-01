"""Week 1: Hash-consed immutable UOps, pattern matching, and bottom-up graph rewriting."""
from __future__ import annotations
import itertools
import math
import struct
import weakref
from enum import Enum, auto
import numpy as np
from uc.dtype import DType, dtypes


class Ops(Enum):
  # Core scalars / symbols
  CONST = auto()
  VAR = auto()
  RANGE = auto()

  # Unary ALU
  NEG = auto()
  NOT = auto()
  SQRT = auto()
  EXP2 = auto()
  LOG2 = auto()
  SIN = auto()
  RECIP = auto()

  # Binary ALU
  ADD = auto()
  SUB = auto()
  MUL = auto()
  DIV = auto()
  MOD = auto()
  MAX = auto()
  MIN = auto()
  CMPLT = auto()
  CMPEQ = auto()
  CMPNE = auto()
  AND = auto()
  OR = auto()
  XOR = auto()
  SHL = auto()
  SHR = auto()

  # Ternary / cast
  WHERE = auto()
  CAST = auto()
  BITCAST = auto()

  # Checks / sink
  ASSERT = auto()
  ASSERTCLOSE = auto()
  PROVE = auto()
  SINK = auto()

  # Memory / loops (Weeks 2–3, 6–7)
  BUFFER = auto()
  LOAD = auto()
  STORE = auto()
  END = auto()
  PARAM = auto()
  LOCAL_ALLOC = auto()
  ACC = auto()
  COPY = auto()
  BARRIER = auto()

  # Tensor / movement / multi (Weeks 4–10)
  TENSOR = auto()
  IOTA = auto()          # arg (shape, axis): the index along `axis`, i32; lowers to the loop variable, no buffer
  EXPAND = auto()
  REDUCE = auto()
  INDEX = auto()
  CONTIGUOUS = auto()
  RESHAPE = auto()
  PERMUTE = auto()
  PAD = auto()
  SHRINK = auto()
  FLIP = auto()
  DETACH = auto()
  ASSIGN = auto()
  GATHER = auto()
  SCATTER_ADD = auto()
  ATTENTION = auto()     # fused scaled-dot-product attention (week 9): src (q, k, v), arg (causal,); backward modes
                         # arg (causal, mode), mode lse/dq/dkv, src (q, k, v[, dO, lse, delta]): see opt_gpu.AttentionPlan
  REDISTRIBUTE = auto()

  # Untyped lambda calculus (Week 1.3)
  LAM_VAR = auto()
  LAM_ABS = auto()
  LAM_APP = auto()


ALU1_OPS = frozenset({Ops.NEG, Ops.NOT, Ops.SQRT, Ops.EXP2, Ops.LOG2, Ops.SIN, Ops.RECIP})
ALU2_OPS = frozenset({
  Ops.ADD, Ops.SUB, Ops.MUL, Ops.DIV, Ops.MOD, Ops.MAX, Ops.MIN,
  Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE, Ops.AND, Ops.OR, Ops.XOR, Ops.SHL, Ops.SHR,
})
CMP_OPS = frozenset({Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE})
COMMUTATIVE_OPS = frozenset({Ops.ADD, Ops.MUL, Ops.MAX, Ops.MIN, Ops.CMPEQ, Ops.CMPNE, Ops.AND, Ops.OR, Ops.XOR})

_CANON_F32_NAN_BITS = b"\x00\x00\xc0\x7f"


def _f32_canon(val) -> tuple[float, bytes]:
  """Round to IEEE-754 binary32, canonicalize NaN to one bit pattern, preserve -0.0."""
  f = float(np.float32(val))
  if math.isnan(f):
    return float("nan"), _CANON_F32_NAN_BITS
  return f, struct.pack("<f", f)


def _wrap_i32(val: int) -> int:
  return ((int(val) + 0x80000000) & 0xFFFFFFFF) - 0x80000000


def _const_norm(dtype, val):
  """Return (normalized_arg, hash_key) for a CONST UOp."""
  if dtype == dtypes.f32:
    f, bits = _f32_canon(val)
    return f, ("f32", bits)
  if dtype == dtypes.i32:
    v = _wrap_i32(val)
    return v, ("i32", v)
  if dtype == dtypes.bool:
    b = bool(val)
    return b, ("bool", b)
  if dtype == dtypes.i64:
    v = ((int(val) + (1 << 63)) & ((1 << 64) - 1)) - (1 << 63)
    return v, ("i64", v)
  if dtype == dtypes.u32:
    v = int(val) & 0xFFFFFFFF
    return v, ("u32", v)
  if dtype == dtypes.u16:
    v = int(val) & 0xFFFF
    return v, ("u16", v)
  if dtype == dtypes.u8:
    v = int(val) & 0xFF
    return v, ("u8", v)
  if dtype == dtypes.i8:
    v = ((int(val) + 0x80) & 0xFF) - 0x80
    return v, ("i8", v)
  if dtype == dtypes.f16:
    f = float(np.float16(val))
    if math.isnan(f):
      return float("nan"), ("f16", b"\x00\x7e")
    return f, ("f16", struct.pack("<e", f))
  if dtype == dtypes.bf16:
    v = int(val) & 0xFFFF
    return v, ("bf16", v)
  return val, (dtype, val)


def _arg_equal(pat_arg, node_arg) -> bool:
  """Compare pattern arg with UOp arg without bool/int aliasing and using canonical f32 bits."""
  if isinstance(pat_arg, bool) != isinstance(node_arg, bool):
    return False
  if isinstance(pat_arg, float) and isinstance(node_arg, float):
    _, pb = _f32_canon(pat_arg)
    _, nb = _f32_canon(node_arg)
    return pb == nb
  return pat_arg == node_arg


class UOp:
  """Hash-consed, immutable IR node. Equal structure yields the exact same object (`is`)."""
  __slots__ = ("op", "dtype", "src", "arg", "_id", "__weakref__")
  _cache: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
  _uid_counter = itertools.count()

  def __new__(cls, op: Ops, dtype: DType | None, src: tuple[UOp, ...] = (), arg=None):
    src_t = tuple(src)
    if op is Ops.CONST:
      arg, arg_key = _const_norm(dtype, arg)
    else:
      arg_key = arg
    # Use child `id()` in key: sound while cached node lives (src keeps children alive),
    # and avoids strong references from cache keys that could pin dead DAGs.
    key = (op, dtype, tuple(id(s) for s in src_t), arg_key)
    existing = cls._cache.get(key)
    if existing is not None:
      return existing
    self = object.__new__(cls)
    object.__setattr__(self, "op", op)
    object.__setattr__(self, "dtype", dtype)
    object.__setattr__(self, "src", src_t)
    object.__setattr__(self, "arg", arg)
    object.__setattr__(self, "_id", next(cls._uid_counter))
    cls._cache[key] = self
    return self

  def __setattr__(self, name, value):
    raise AttributeError("UOp is immutable")

  def __delattr__(self, name):
    raise AttributeError("UOp is immutable")

  @classmethod
  def const(cls, dtype: DType, value) -> UOp:
    return cls(Ops.CONST, dtype, (), value)

  def toposort(self) -> list[UOp]:
    """Iterative post-order traversal: sources before users, each node once, self last."""
    order: list[UOp] = []
    visited: set[UOp] = set()
    stack: list[tuple[UOp, bool]] = [(self, False)]
    while stack:
      node, expanded = stack.pop()
      if expanded:
        order.append(node)
        continue
      if node in visited:
        continue
      visited.add(node)
      stack.append((node, True))
      for s in reversed(node.src):
        if s not in visited:
          stack.append((s, False))
    return order

  def render(self) -> str:
    """Iterative human-readable UIR-style dump of the DAG rooted at self."""
    nodes = self.toposort()
    names: dict[UOp, str] = {}
    lines: list[str] = []
    for i, n in enumerate(nodes):
      name = f"%u{i}"
      names[n] = name
      srcs = " ".join(names[s] for s in n.src)
      dt = str(n.dtype) if n.dtype is not None else "_"
      if n.op is Ops.CONST:
        lines.append(f"{name} = const {dt} {n.arg!r}")
      elif n.arg is not None:
        tail = f" {srcs}" if srcs else ""
        lines.append(f"{name} = {n.op.name.lower()} {dt}{tail} [{n.arg!r}]")
      else:
        tail = f" {srcs}" if srcs else ""
        lines.append(f"{name} = {n.op.name.lower()} {dt}{tail}")
    return "\n".join(lines)

  def __repr__(self) -> str:
    return f"UOp({self.op.name}, {self.dtype}, src={len(self.src)}, arg={self.arg!r})"


class UPat:
  """Structural pattern over UOps."""
  __slots__ = ("op", "dtype", "src", "name", "arg", "_ops", "_dtypes")

  def __init__(self, op=None, dtype=None, src=None, name: str | None = None, arg=None):
    self.op = op
    self.dtype = dtype
    self.src = tuple(src) if src is not None else None
    self.name = name
    self.arg = arg
    if op is None:
      self._ops = None
    elif isinstance(op, Ops):
      self._ops = frozenset((op,))
    else:
      self._ops = frozenset(op)
    if dtype is None:
      self._dtypes = None
    elif isinstance(dtype, DType):
      self._dtypes = frozenset((dtype,))
    else:
      self._dtypes = frozenset(dtype)

  @staticmethod
  def var(name: str | None = None, dtype=None) -> UPat:
    return UPat(dtype=dtype, name=name)

  @staticmethod
  def const(name: str | None = None, dtype=None, arg=None) -> UPat:
    return UPat(Ops.CONST, dtype=dtype, name=name, arg=arg)

  def match(self, u: UOp, bindings: dict[str, UOp] | None = None) -> dict[str, UOp] | None:
    """Match self against u. Returns updated bindings dict on success, or None."""
    b = {} if bindings is None else dict(bindings)
    stack: list[tuple[UPat, UOp]] = [(self, u)]
    while stack:
      pat, node = stack.pop()
      if pat._ops is not None and node.op not in pat._ops:
        return None
      if pat._dtypes is not None and node.dtype not in pat._dtypes:
        return None
      if pat.arg is not None and not _arg_equal(pat.arg, node.arg):
        return None
      if pat.name is not None:
        prev = b.get(pat.name)
        if prev is not None:
          if prev is not node:
            return None
        else:
          b[pat.name] = node
      if pat.src is not None:
        if len(pat.src) != len(node.src):
          return None
        for ps, ns in zip(pat.src, node.src):
          stack.append((ps, ns))
    return b


class PatternMatcher:
  """Ordered list of (UPat, fn) rewrite rules, bucketed by Ops while preserving rule order."""

  def __init__(self, patterns: list[tuple[UPat, object]]):
    self._all = list(patterns)
    self._by_op: dict[Ops, list[tuple[UPat, object]]] = {}
    self._wild: list[tuple[UPat, object]] = []
    for pat, fn in self._all:
      if pat._ops is None:
        self._wild.append((pat, fn))
        for lst in self._by_op.values():
          lst.append((pat, fn))
      else:
        for op in pat._ops:
          if op not in self._by_op:
            # Preserve any earlier wildcard rules ahead of this first op-specific rule
            self._by_op[op] = [p for p in self._all[:self._all.index((pat, fn))] if p[0]._ops is None]
          self._by_op[op].append((pat, fn))

  def rewrite(self, u: UOp) -> UOp | None:
    rules = self._by_op.get(u.op, self._wild)
    for pat, fn in rules:
      bindings = pat.match(u)
      if bindings is not None:
        res = fn(**bindings)
        if res is not None:
          return res
    return None


def graph_rewrite(sink: UOp, pm: PatternMatcher) -> UOp:
  """Iterative bottom-up, memoized fixed-point graph rewrite."""
  cache: dict[UOp, UOp] = {}
  # Stack frames:
  #   (0, u)              -> expand u's children, then run rewrite frame
  #   (1, u)              -> rebuild u from cached children, apply pm.rewrite
  #   (2, u, cur, target) -> finish rewriting u after target reaches fixed point
  stack: list[tuple] = [(0, sink)]
  while stack:
    frame = stack.pop()
    tag = frame[0]
    if tag == 0:
      u = frame[1]
      if u in cache:
        continue
      stack.append((1, u))
      for s in reversed(u.src):
        if s not in cache:
          stack.append((0, s))
    elif tag == 1:
      u = frame[1]
      if u in cache:
        continue
      old_src = u.src
      new_src = tuple(cache[s] for s in old_src)
      if len(new_src) == len(old_src) and all(a is b for a, b in zip(new_src, old_src)):
        cur = u
      else:
        cur = UOp(u.op, u.dtype, new_src, u.arg)
        if cur in cache:
          cache[u] = cache[cur]
          continue
      rewritten = pm.rewrite(cur)
      if rewritten is None or rewritten is cur:
        cache[u] = cur
        if cur is not u:
          cache[cur] = cur
      else:
        stack.append((2, u, cur, rewritten))
        if rewritten not in cache:
          stack.append((0, rewritten))
    else:
      _, u, cur, target = frame
      final = cache[target]
      cache[u] = final
      if cur is not u:
        cache[cur] = final
  return cache[sink]
