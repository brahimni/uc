"""Weeks 1–3: UIR text -> hash-consed UOps with strict static type checking (docs/uir-spec.md)."""
from __future__ import annotations
from dataclasses import dataclass, field
import itertools
import math
import re
from uc.dtype import dtypes
from uc.errors import CompileError
from uc.ir import ExecScope
from uc.symbolic import I32_MIN, I32_MAX
from uc.uop import Ops, UOp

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
_KWARGS = {"assertclose": {"atol", "rtol"}}
_ALL_OPS = (
  set(_ALU2_MAP) | set(_ALU1_MAP)
  | {"where", "cast", "var", "assert", "assertclose", "prove", "buffer", "load", "store", "range", "end"}
)

BUFFER_OPS = frozenset({Ops.BUFFER, Ops.STORE, Ops.END, Ops.COPY, Ops.PARAM, Ops.LOCAL_ALLOC})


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

  def _need_val(self, x) -> UOp:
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
      raise CompileError(f"line {self.line}: unexpected list literal")
    return a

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
      dt = uargs[0].dtype
      if str(dt) not in _ALLOWED_DT[op]:
        raise CompileError(f"line {L}: {op} not defined for {dt}")
      if op in ("div", "mod") and dt == dtypes.i32 and uargs[1].op is Ops.CONST and uargs[1].arg == 0:
        raise CompileError(f"line {L}: integer {op} by zero")
      if op in ("shl", "shr") and uargs[1].op is Ops.CONST and not (0 <= uargs[1].arg <= 31):
        raise CompileError(f"line {L}: shift amount {uargs[1].arg} out of range [0, 31]")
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
      if idx.dtype != dtypes.i32:
        raise CompileError(f"line {L}: load: index must be i32, got {idx.dtype}")
      return UOp(Ops.LOAD, b.dtype, (b, idx))

    if op == "store":
      need(3)
      b = self._need_buf(args[0], "store")
      idx = self._need_val(args[1])
      if idx.dtype != dtypes.i32:
        raise CompileError(f"line {L}: store: index must be i32, got {idx.dtype}")
      val = self._need_val(args[2])
      if val.dtype != b.dtype:
        raise CompileError(f"line {L}: store: value dtype {val.dtype} != buffer dtype {b.dtype}")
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

    if op == "prove":
      need(1)
      x = self._need_val(args[0])
      if x.dtype != dtypes.bool:
        raise CompileError(f"line {L}: prove needs a scalar bool, got {x.dtype}")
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
  """Parse a UIR source string (Weeks 1–3) into a type-checked Program."""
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
