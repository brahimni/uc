"""Weeks 1–5: UIR text -> hash-consed UOps with strict static type & shape checking (docs/uir-spec.md)."""
from __future__ import annotations
from dataclasses import dataclass, field
import itertools
import math
import re
import weakref
from uc.dtype import dtypes
from uc.errors import CompileError
from uc.ir import ExecScope
from uc.symbolic import I32_MIN, I32_MAX
from uc.uop import ALU1_OPS, ALU2_OPS, Ops, UOp

_TOKEN = re.compile(
  r"\s*(?:(%[A-Za-z_][\w.]*)"
  r"|(-?(?:inf|nan)\b|-?\d+\.\d*(?:[eE][+-]?\d+)?|-?\d+[eE][+-]?\d+)"
  r"|(-?\d+)"
  r"|([A-Za-z_][\w]*)"
  r"|([()\[\]=]))"
)

_ALU2_MAP = {
  "add": Ops.ADD, "sub": Ops.SUB, "mul": Ops.MUL, "div": Ops.DIV, "mod": Ops.MOD,
  "max": Ops.MAX, "min": Ops.MIN,
  "cmplt": Ops.CMPLT, "cmpeq": Ops.CMPEQ, "cmpne": Ops.CMPNE,
  "and": Ops.AND, "or": Ops.OR, "xor": Ops.XOR,
  "shl": Ops.SHL, "shr": Ops.SHR,
}
_ALU1_MAP = {
  "neg": Ops.NEG, "not": Ops.NOT,
  "sqrt": Ops.SQRT, "exp2": Ops.EXP2, "log2": Ops.LOG2, "sin": Ops.SIN, "recip": Ops.RECIP,
}
_ALLOWED_DT = {
  "add": ("i32", "f32"), "sub": ("i32", "f32"), "mul": ("i32", "f32"),
  "div": ("i32", "f32"), "mod": ("i32",), "neg": ("i32", "f32"),
  "max": ("i32", "f32"), "min": ("i32", "f32"),
  "cmplt": ("bool", "i32", "f32"), "cmpeq": ("bool", "i32", "f32"), "cmpne": ("bool", "i32", "f32"),
  "and": ("bool", "i32"), "or": ("bool", "i32"), "xor": ("bool", "i32"), "not": ("bool",),
  "shl": ("i32",), "shr": ("i32",),
  "sqrt": ("f32",), "exp2": ("f32",), "log2": ("f32",), "sin": ("f32",), "recip": ("f32",),
}
_UI_DTYPES = {"bool": dtypes.bool, "i32": dtypes.i32, "f32": dtypes.f32}
_KWARGS = {"assertclose": {"atol", "rtol"}, "reduce": {"op", "pop"}}
_ALL_OPS = (
  set(_ALU2_MAP) | set(_ALU1_MAP)
  | {
    "where", "cast", "var", "assert", "assertclose", "prove",
    "buffer", "load", "store", "range", "end",
    "expand", "reduce", "index", "contiguous",
    "reshape", "permute", "pad", "shrink", "flip",
  }
)

BUFFER_OPS = frozenset({Ops.BUFFER, Ops.STORE, Ops.END, Ops.COPY, Ops.PARAM, Ops.LOCAL_ALLOC})
TENSOR_OPS = frozenset({
  Ops.TENSOR, Ops.EXPAND, Ops.REDUCE, Ops.INDEX, Ops.CONTIGUOUS,
  Ops.RESHAPE, Ops.PERMUTE, Ops.PAD, Ops.SHRINK, Ops.FLIP,
  Ops.GATHER, Ops.SCATTER_ADD, Ops.DETACH, Ops.IOTA,
})
MOVEMENT_OPS = frozenset({Ops.EXPAND, Ops.RESHAPE, Ops.PERMUTE, Ops.PAD, Ops.SHRINK, Ops.FLIP})


def is_buffer_uop(u: UOp) -> bool:
  return u.op in BUFFER_OPS


def buf_size(u: UOp) -> int:
  """Return the element count of a buffer-version UOp."""
  cur = u
  while True:
    if cur.op is Ops.BUFFER:
      return int(cur.arg[1])
    if cur.op in (Ops.STORE, Ops.END, Ops.COPY):
      cur = cur.src[0]
      continue
    if cur.op in (Ops.PARAM, Ops.LOCAL_ALLOC):
      return int(cur.arg[1])
    raise CompileError(f"cannot determine buffer size of {cur!r}")


def chain_root(u: UOp) -> UOp:
  """Structural chain root: unwrap directly nested ENDs, then walk STOREs."""
  cur = u
  while cur.op is Ops.END:
    cur = cur.src[0]
  while cur.op is Ops.STORE:
    cur = cur.src[0]
  return cur


_shape_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def shape_of(u: UOp) -> tuple[int, ...]:
  """Infer the tensor shape of a UOp iteratively (cached weakly)."""
  cached = _shape_cache.get(u)
  if cached is not None:
    return cached
  stack: list[tuple[UOp, bool]] = [(u, False)]
  while stack:
    node, expanded = stack.pop()
    if node in _shape_cache:
      continue
    op = node.op
    if op in (Ops.CONST, Ops.VAR, Ops.RANGE, Ops.LOAD, Ops.INDEX, Ops.ACC):
      _shape_cache[node] = ()
      continue
    if op is Ops.TENSOR:
      if len(node.arg) == 3 and node.arg[0] == "buf":
        _shape_cache[node] = tuple(node.arg[2])
      else:
        _shape_cache[node] = tuple(node.arg[0])
      continue
    if op is Ops.SCATTER_ADD or op is Ops.IOTA:
      _shape_cache[node] = tuple(node.arg[0])
      continue
    if op is Ops.ATTENTION:
      if not expanded:
        stack.append((node, True))
        stack.extend((s, False) for s in node.src)
        continue
      (B, H, T, D), S, E = _shape_cache[node.src[0]], _shape_cache[node.src[1]][2], _shape_cache[node.src[2]][3]
      mode = node.arg[1] if len(node.arg) > 1 else "fwd"      # see uc.opt_gpu.AttentionPlan
      _shape_cache[node] = {"fwd": (B, H, T, E), "lse": (B, H, T), "fwdlse": (B, H, T, E + 1), "dq": (B, H, T, D),
                            "dkv": (B, H, S, D + E)}[mode]
      continue
    if op is Ops.GATHER:
      if not expanded:
        stack.append((node, True))
        stack.append((node.src[0], False))
        stack.append((node.src[1], False))
        continue
      src_s = _shape_cache[node.src[0]]
      idx_s = _shape_cache[node.src[1]]
      axis = int(node.arg)
      _shape_cache[node] = src_s[:axis] + idx_s + src_s[axis + 1:]
      continue
    if op in (Ops.EXPAND, Ops.RESHAPE):
      _shape_cache[node] = tuple(node.arg)
      continue
    if op is Ops.PAD:
      if not expanded:
        stack.append((node, True))
        stack.append((node.src[0], False))
        continue
      xs = _shape_cache[node.src[0]]
      _shape_cache[node] = tuple(d + b + e for d, (b, e) in zip(xs, node.arg))
      continue
    if op is Ops.SHRINK:
      _shape_cache[node] = tuple(e - s for s, e in node.arg)
      continue
    if op is Ops.PERMUTE:
      if not expanded:
        stack.append((node, True))
        stack.append((node.src[0], False))
        continue
      xs = _shape_cache[node.src[0]]
      _shape_cache[node] = tuple(xs[p] for p in node.arg)
      continue
    if op is Ops.REDUCE:
      if not expanded:
        stack.append((node, True))
        stack.append((node.src[0], False))
        continue
      xs = _shape_cache[node.src[0]]
      axes = set(node.arg[1])
      _shape_cache[node] = tuple(d for i, d in enumerate(xs) if i not in axes)
      continue
    if op in (Ops.FLIP, Ops.CONTIGUOUS, Ops.DETACH, Ops.CAST, Ops.BITCAST) or op in ALU1_OPS:
      if not expanded:
        stack.append((node, True))
        stack.append((node.src[0], False))
        continue
      _shape_cache[node] = _shape_cache[node.src[0]]
      continue
    if op in ALU2_OPS:
      if not expanded:
        stack.append((node, True))
        stack.append((node.src[0], False))
        continue
      _shape_cache[node] = _shape_cache[node.src[0]]
      continue
    if op is Ops.WHERE:
      if not expanded:
        stack.append((node, True))
        stack.append((node.src[1], False))
        continue
      _shape_cache[node] = _shape_cache[node.src[1]]
      continue
    _shape_cache[node] = ()
  return _shape_cache[u]


@dataclass
class Check:
  op: str               # "assert" | "assertclose" | "prove"
  args: tuple[UOp, ...]
  kw: dict[str, float]
  line: int


@dataclass
class Program:
  stmts: list[UOp] = field(default_factory=list)
  checks: list[Check] = field(default_factory=list)
  env: dict[str, UOp] = field(default_factory=dict)
  directives: dict[str, str] = field(default_factory=dict)


class _ListLit:
  __slots__ = ("items",)

  def __init__(self, items: list):
    self.items = items


def parse_directives(src: str) -> dict[str, str]:
  out: dict[str, str] = {}
  for raw in src.splitlines():
    code, _, comment = raw.partition("#")
    if code.strip():
      break
    m = re.match(r"\s*([\w-]+)\s*:\s*(\S+)", comment)
    if m:
      out[m.group(1)] = m.group(2)
  return out


def _tokenize(s: str, line: int) -> list[tuple[str, str]]:
  out: list[tuple[str, str]] = []
  pos = 0
  s = s.rstrip()
  while pos < len(s):
    m = _TOKEN.match(s, pos)
    if not m or m.end() == pos:
      if s[pos:].strip() == "":
        break
      raise CompileError(f"line {line}: cannot tokenize {s[pos:]!r}")
    pos = m.end()
    ref, flt, integer, ident, punct = m.groups()
    if ref: out.append(("ref", ref[1:]))
    elif flt: out.append(("float", flt))
    elif integer: out.append(("int", integer))
    elif ident: out.append(("ident", ident))
    else: out.append(("p", punct))
  return out


class _LineParser:
  def __init__(self, toks, env: dict[str, UOp], line: int, stmt_name: str,
               checks: list[Check], var_counter, buf_counter, range_counter):
    self.t = toks
    self.i = 0
    self.env = env
    self.line = line
    self.stmt_name = stmt_name
    self.checks = checks
    self.var_counter = var_counter
    self.buf_counter = buf_counter
    self.range_counter = range_counter

  def peek(self, k: int = 0):
    return self.t[self.i + k] if self.i + k < len(self.t) else (None, None)

  def take(self):
    tok = self.peek()
    self.i += 1
    if tok[0] is None:
      raise CompileError(f"line {self.line}: unexpected end of line")
    return tok

  def expect(self, p: str):
    tok = self.take()
    if tok != ("p", p):
      raise CompileError(f"line {self.line}: expected {p!r}, got {tok[1]!r}")

  def _list_to_tensor(self, lit: _ListLit) -> UOp:
    L = self.line

    def infer(item):
      if isinstance(item, _ListLit):
        if not item.items:
          raise CompileError(f"line {L}: empty list literal")
        s0, f0 = infer(item.items[0])
        flat = list(f0)
        for sub in item.items[1:]:
          si, fi = infer(sub)
          if si != s0:
            raise CompileError(f"line {L}: ragged list literal")
          flat.extend(fi)
        return (len(item.items),) + s0, flat
      if isinstance(item, UOp) and item.op is Ops.CONST:
        return (), [item]
      raise CompileError(f"line {L}: list literals may only contain literals")

    shape, flat = infer(lit)
    dts = {c.dtype for c in flat}
    if len(dts) != 1:
      raise CompileError(f"line {L}: mixed dtypes in list literal")
    dt = dts.pop()
    return UOp(Ops.TENSOR, dt, (), (shape, tuple(c.arg for c in flat)))

  def _need_val(self, x) -> UOp:
    if isinstance(x, _ListLit):
      return self._list_to_tensor(x)
    if not isinstance(x, UOp):
      raise CompileError(f"line {self.line}: expected a value, got {x!r}")
    if is_buffer_uop(x):
      raise CompileError(f"line {self.line}: expected a value, got a buffer")
    return x

  def _need_buf(self, x, op: str) -> UOp:
    if not isinstance(x, UOp) or not is_buffer_uop(x):
      raise CompileError(f"line {self.line}: {op}: expected a buffer")
    return x

  def _static_i32(self, x) -> int:
    if isinstance(x, UOp) and x.op is Ops.CONST and x.dtype == dtypes.i32:
      return int(x.arg)
    raise CompileError(f"line {self.line}: expected static i32 constant, got {x!r}")

  def _flat_ints(self, args: list) -> tuple[int, ...]:
    out: list[int] = []
    for a in args:
      if isinstance(a, _ListLit):
        for it in a.items:
          out.append(self._static_i32(it))
      else:
        out.append(self._static_i32(a))
    return tuple(out)

  def _static_pairs(self, a, op: str) -> tuple[tuple[int, int], ...]:
    if not isinstance(a, _ListLit):
      raise CompileError(f"line {self.line}: {op}: expected list of [a b] pairs")
    pairs = []
    for it in a.items:
      if not isinstance(it, _ListLit) or len(it.items) != 2:
        raise CompileError(f"line {self.line}: {op}: expected [a b] pair")
      pairs.append((self._static_i32(it.items[0]), self._static_i32(it.items[1])))
    return tuple(pairs)

  def atom(self):
    kind, v = self.take()
    if kind == "ref":
      if v not in self.env:
        raise CompileError(f"line {self.line}: undefined %{v}")
      return self.env[v]
    if kind == "int":
      x = int(v)
      if not I32_MIN <= x <= I32_MAX:
        raise CompileError(f"line {self.line}: i32 literal {x} out of range")
      return UOp.const(dtypes.i32, x)
    if kind == "float":
      return UOp.const(dtypes.f32, float(v))
    if kind == "ident":
      if v in ("true", "false"):
        return UOp.const(dtypes.bool, v == "true")
      return v
    if (kind, v) == ("p", "("):
      node = self.expr()
      self.expect(")")
      return node
    if (kind, v) == ("p", "["):
      items = []
      while self.peek() != ("p", "]"):
        items.append(self.atom())
      self.expect("]")
      return _ListLit(items)
    raise CompileError(f"line {self.line}: unexpected token {v!r}")

  def expr(self) -> UOp:
    kind, v = self.peek()
    if kind == "ident" and v in _ALL_OPS:
      self.take()
      args: list = []
      kw: dict = {}
      seen_kw = False
      while self.peek()[0] is not None and self.peek() != ("p", ")"):
        if self.peek()[0] == "ident" and self.peek(1) == ("p", "="):
          key = self.take()[1]
          self.take()  # '='
          if key in kw:
            raise CompileError(f"line {self.line}: duplicate keyword argument {key!r}")
          kw[key] = self.atom()
          seen_kw = True
        else:
          if seen_kw:
            raise CompileError(f"line {self.line}: positional argument after keyword argument")
          args.append(self.atom())
      if bad := set(kw) - _KWARGS.get(v, set()):
        raise CompileError(f"line {self.line}: {v} takes no keyword argument {sorted(bad)[0]!r}")
      return self._build(v, args, kw)
    a = self.atom()
    if isinstance(a, str):
      raise CompileError(f"line {self.line}: unknown op {a!r}")
    if isinstance(a, _ListLit):
      return self._list_to_tensor(a)
    return a

  def _const_vals(self, u: UOp):
    if u.op is Ops.CONST:
      return (u.arg,)
    if u.op is Ops.TENSOR:
      return u.arg[1]
    return None

  def _build(self, op: str, args: list, kw: dict) -> UOp:
    L = self.line

    def need(k: int):
      if len(args) != k:
        raise CompileError(f"line {L}: {op} takes {k} arguments, got {len(args)}")

    if op in _ALU2_MAP or op in _ALU1_MAP:
      need(2 if op in _ALU2_MAP else 1)
      uargs = tuple(self._need_val(x) for x in args)
      dts = {x.dtype for x in uargs}
      if len(dts) != 1:
        raise CompileError(f"line {L}: {op}: dtype mismatch {sorted(str(d) for d in dts)}")
      shapes = {shape_of(x) for x in uargs}
      if len(shapes) != 1:
        raise CompileError(f"line {L}: {op}: shape mismatch {sorted(shapes)}")
      dt = uargs[0].dtype
      if str(dt) not in _ALLOWED_DT[op]:
        raise CompileError(f"line {L}: {op} not defined for {dt}")
      if op in ("div", "mod") and dt == dtypes.i32:
        cv = self._const_vals(uargs[1])
        if cv is not None and any(v == 0 for v in cv):
          raise CompileError(f"line {L}: integer {op} by zero")
      if op in ("shl", "shr"):
        cv = self._const_vals(uargs[1])
        if cv is not None and any(not (0 <= v <= 31) for v in cv):
          raise CompileError(f"line {L}: shift amount out of range [0, 31]")
      uop = _ALU2_MAP[op] if op in _ALU2_MAP else _ALU1_MAP[op]
      out_dt = dtypes.bool if op.startswith("cmp") else dt
      return UOp(uop, out_dt, uargs)

    if op == "where":
      need(3)
      c, a, b = (self._need_val(x) for x in args)
      if c.dtype != dtypes.bool:
        raise CompileError(f"line {L}: where condition must be bool, got {c.dtype}")
      if a.dtype != b.dtype:
        raise CompileError(f"line {L}: where: dtype mismatch {a.dtype} vs {b.dtype}")
      if not (shape_of(c) == shape_of(a) == shape_of(b)):
        raise CompileError(f"line {L}: where: shape mismatch {shape_of(c)}, {shape_of(a)}, {shape_of(b)}")
      return UOp(Ops.WHERE, a.dtype, (c, a, b))

    if op == "cast":
      need(2)
      x = self._need_val(args[0])
      if not isinstance(args[1], str) or args[1] not in _UI_DTYPES:
        raise CompileError(f"line {L}: cast: unknown dtype {args[1]!r}")
      return UOp(Ops.CAST, _UI_DTYPES[args[1]], (x,))

    if op == "var":
      need(2)
      lo, hi = self._static_i32(args[0]), self._static_i32(args[1])
      if lo > hi:
        raise CompileError(f"line {L}: var: empty interval [{lo}, {hi}]")
      uid = next(self.var_counter)
      return UOp(Ops.VAR, dtypes.i32, (), (lo, hi, f"{self.stmt_name}_{uid}"))

    if op == "range":
      need(1)
      n = self._static_i32(args[0])
      if n <= 0:
        raise CompileError(f"line {L}: range size must be positive, got {n}")
      rid = next(self.range_counter)
      return UOp(Ops.RANGE, dtypes.i32, (), (n, rid, ExecScope.SERIAL))

    if op == "buffer":
      need(2)
      if not isinstance(args[0], str) or args[0] not in _UI_DTYPES:
        raise CompileError(f"line {L}: buffer: unknown dtype {args[0]!r}")
      dt = _UI_DTYPES[args[0]]
      if isinstance(args[1], _ListLit):
        items = args[1].items
        if not items:
          raise CompileError(f"line {L}: buffer initializer cannot be empty")
        vals = []
        for it in items:
          if not (isinstance(it, UOp) and it.op is Ops.CONST):
            raise CompileError(f"line {L}: buffer initializer must be a flat list of literals")
          if it.dtype != dt:
            raise CompileError(f"line {L}: buffer initializer dtype mismatch: expected {dt}, got {it.dtype}")
          vals.append(it.arg)
        init = tuple(vals)
        size = len(init)
      else:
        size = self._static_i32(args[1])
        if size <= 0:
          raise CompileError(f"line {L}: buffer size must be positive, got {size}")
        init = None
      bid = next(self.buf_counter)
      return UOp(Ops.BUFFER, dt, (), (bid, size, init))

    if op == "load":
      need(2)
      b = self._need_buf(args[0], "load")
      idx = self._need_val(args[1])
      if idx.dtype != dtypes.i32 or shape_of(idx) != ():
        raise CompileError(f"line {L}: load: index must be scalar i32")
      return UOp(Ops.LOAD, b.dtype, (b, idx))

    if op == "store":
      need(3)
      b = self._need_buf(args[0], "store")
      idx = self._need_val(args[1])
      if idx.dtype != dtypes.i32 or shape_of(idx) != ():
        raise CompileError(f"line {L}: store: index must be scalar i32")
      val = self._need_val(args[2])
      if val.dtype != b.dtype or shape_of(val) != ():
        raise CompileError(f"line {L}: store: value must be scalar {b.dtype}")
      return UOp(Ops.STORE, b.dtype, (b, idx, val))

    if op == "end":
      if len(args) < 2:
        raise CompileError(f"line {L}: end needs a store chain and at least one range")
      chain = self._need_buf(args[0], "end")
      ranges = []
      for r in args[1:]:
        if not isinstance(r, UOp) or r.op is not Ops.RANGE:
          raise CompileError(f"line {L}: end: expected range arguments")
        ranges.append(r)
      if len(set(ranges)) != len(ranges):
        raise CompileError(f"line {L}: end: duplicate range")
      return UOp(Ops.END, chain.dtype, (chain, *ranges))

    if op == "expand":
      if len(args) < 2:
        raise CompileError(f"line {L}: expand needs a tensor and a target shape")
      x = self._need_val(args[0])
      target = self._flat_ints(args[1:])
      if any(s <= 0 for s in target):
        raise CompileError(f"line {L}: expand dimensions must be positive: {target}")
      xs = shape_of(x)
      if xs != () and (len(xs) != len(target) or any(s != d and s != 1 for s, d in zip(xs, target))):
        raise CompileError(f"line {L}: cannot expand {xs} to {target}")
      return UOp(Ops.EXPAND, x.dtype, (x,), target)

    if op == "reduce":
      need(1)
      x = self._need_val(args[0])
      rop = kw.get("op")
      if rop not in ("add", "mul", "max", "min"):
        raise CompileError(f"line {L}: reduce: bad op {rop!r}")
      pop = self._static_i32(kw["pop"]) if "pop" in kw else 1
      xs = shape_of(x)
      if not 0 <= pop <= len(xs):
        raise CompileError(f"line {L}: reduce: pop={pop} on rank {len(xs)}")
      if x.dtype == dtypes.bool:
        raise CompileError(f"line {L}: reduce not defined for bool")
      axes = tuple(range(len(xs) - pop, len(xs)))
      if rop in ("max", "min") and pop > 0 and any(xs[a] == 0 for a in axes):
        raise CompileError(f"line {L}: reduce {rop} over zero-sized axis")
      return UOp(Ops.REDUCE, x.dtype, (x,), (rop, axes))

    if op == "index":
      if len(args) < 1:
        raise CompileError(f"line {L}: index needs a tensor")
      x = self._need_val(args[0])
      idxs = tuple(self._static_i32(i) for i in args[1:])
      xs = shape_of(x)
      if len(idxs) != len(xs):
        raise CompileError(f"line {L}: index: need {len(xs)} indices, got {len(idxs)}")
      if any(not 0 <= i < d for i, d in zip(idxs, xs)):
        raise CompileError(f"line {L}: index out of bounds {idxs} for shape {xs}")
      return UOp(Ops.INDEX, x.dtype, (x,), idxs)

    if op == "contiguous":
      need(1)
      x = self._need_val(args[0])
      return UOp(Ops.CONTIGUOUS, x.dtype, (x,))

    if op in ("reshape", "permute", "flip"):
      if len(args) < 2:
        raise CompileError(f"line {L}: {op} needs a tensor and an argument")
      x = self._need_val(args[0])
      xs = shape_of(x)
      arg = self._flat_ints(args[1:])
      if op == "reshape":
        if any(s <= 0 for s in arg) or math.prod(arg) != math.prod(xs):
          raise CompileError(f"line {L}: cannot reshape {xs} to {arg}")
        return UOp(Ops.RESHAPE, x.dtype, (x,), arg)
      if op == "permute":
        if sorted(arg) != list(range(len(xs))):
          raise CompileError(f"line {L}: bad permutation {arg} for rank {len(xs)}")
        return UOp(Ops.PERMUTE, x.dtype, (x,), arg)
      # flip
      if any(not 0 <= d < len(xs) for d in arg) or len(set(arg)) != len(arg):
        raise CompileError(f"line {L}: bad flip axes {arg} for rank {len(xs)}")
      return UOp(Ops.FLIP, x.dtype, (x,), arg)

    if op in ("pad", "shrink"):
      need(2)
      x = self._need_val(args[0])
      xs = shape_of(x)
      pairs = self._static_pairs(args[1], op)
      if len(pairs) != len(xs):
        raise CompileError(f"line {L}: {op}: need {len(xs)} pairs, got {len(pairs)}")
      if op == "pad":
        if any(b < 0 or e < 0 for b, e in pairs):
          raise CompileError(f"line {L}: negative padding {pairs}")
        return UOp(Ops.PAD, x.dtype, (x,), pairs)
      if any(not 0 <= s <= e <= d for d, (s, e) in zip(xs, pairs)):
        raise CompileError(f"line {L}: bad shrink {pairs} for shape {xs}")
      return UOp(Ops.SHRINK, x.dtype, (x,), pairs)

    if op == "prove":
      need(1)
      x = self._need_val(args[0])
      if x.dtype != dtypes.bool or shape_of(x) != ():
        raise CompileError(f"line {L}: prove needs a scalar bool, got {x.dtype} {shape_of(x)}")
      node = UOp(Ops.PROVE, dtypes.bool, (x,), L)
      self.checks.append(Check("prove", (x,), {}, L))
      return node

    if op in ("assert", "assertclose"):
      if op == "assert" and len(args) == 1:
        x = self._need_val(args[0])
        if x.dtype != dtypes.bool:
          raise CompileError(f"line {L}: assert with one argument needs bool, got {x.dtype}")
        node = UOp(Ops.ASSERT, dtypes.bool, (x,), L)
        self.checks.append(Check("assert", (x,), {}, L))
        return node
      need(2)
      a, b = self._need_val(args[0]), self._need_val(args[1])
      if a.dtype != b.dtype:
        raise CompileError(f"line {L}: {op}: dtype mismatch {a.dtype} vs {b.dtype}")
      if shape_of(a) != shape_of(b):
        raise CompileError(f"line {L}: {op}: shape mismatch {shape_of(a)} vs {shape_of(b)}")
      kw_vals: dict[str, float] = {}
      if op == "assertclose":
        if a.dtype != dtypes.f32:
          raise CompileError(f"line {L}: assertclose needs f32, got {a.dtype}")
        for k in ("atol", "rtol"):
          if k in kw:
            kv = kw[k]
            if not (isinstance(kv, UOp) and kv.op is Ops.CONST and kv.dtype in (dtypes.f32, dtypes.i32)):
              raise CompileError(f"line {L}: assertclose: {k} must be a numeric constant")
            fv = float(kv.arg)
            if math.isnan(fv) or fv < 0.0:
              raise CompileError(f"line {L}: assertclose: {k} must be non-negative")
            kw_vals[k] = fv
      uop = Ops.ASSERT if op == "assert" else Ops.ASSERTCLOSE
      node = UOp(uop, dtypes.bool, (a, b), L)
      self.checks.append(Check(op, (a, b), kw_vals, L))
      return node

    raise CompileError(f"line {L}: unknown op {op!r}")


def parse_uir(src: str) -> Program:
  """Parse a UIR source string (Weeks 1–5) into a type- and shape-checked Program."""
  prog = Program(directives=parse_directives(src))
  var_counter = itertools.count()
  buf_counter = itertools.count()
  range_counter = itertools.count()
  for ln, raw in enumerate(src.splitlines(), 1):
    code, _, _ = raw.partition("#")
    if not code.strip():
      continue
    m = re.match(r"\s*%([A-Za-z_][\w.]*)\s*=(.*)", code)
    if not m:
      raise CompileError(f"line {ln}: expected '%name = ...'")
    name, rest = m.groups()
    if name in prog.env:
      raise CompileError(f"line {ln}: %{name} redefined")
    p = _LineParser(
      _tokenize(rest, ln), prog.env, ln, name, prog.checks,
      var_counter, buf_counter, range_counter,
    )
    node = p.expr()
    if p.peek()[0] is not None:
      raise CompileError(f"line {ln}: trailing tokens")
    prog.env[name] = node
    prog.stmts.append(node)
  return prog
