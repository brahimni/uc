"""Week 1: UIR text -> hash-consed UOps with strict static type checking (docs/uir-spec.md)."""
from __future__ import annotations
from dataclasses import dataclass, field
import itertools
import math
import re
from uc.dtype import DType, dtypes
from uc.errors import CompileError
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
_ALL_OPS = set(_ALU2_MAP) | set(_ALU1_MAP) | {"where", "cast", "var", "assert", "assertclose", "prove"}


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
  def __init__(self, toks, env: dict[str, UOp], line: int, stmt_name: str, checks: list[Check], var_counter):
    self.t = toks
    self.i = 0
    self.env = env
    self.line = line
    self.stmt_name = stmt_name
    self.checks = checks
    self.var_counter = var_counter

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

  def _need_uop(self, x, what: str = "value") -> UOp:
    if not isinstance(x, UOp):
      raise CompileError(f"line {self.line}: expected {what}, got {x!r}")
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
    return a

  def _build(self, op: str, args: list, kw: dict) -> UOp:
    L = self.line

    def need(k: int):
      if len(args) != k:
        raise CompileError(f"line {L}: {op} takes {k} arguments, got {len(args)}")

    if op in _ALU2_MAP or op in _ALU1_MAP:
      need(2 if op in _ALU2_MAP else 1)
      uargs = tuple(self._need_uop(x) for x in args)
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
      c, a, b = (self._need_uop(x) for x in args)
      if c.dtype != dtypes.bool:
        raise CompileError(f"line {L}: where condition must be bool, got {c.dtype}")
      if a.dtype != b.dtype:
        raise CompileError(f"line {L}: where: dtype mismatch {a.dtype} vs {b.dtype}")
      return UOp(Ops.WHERE, a.dtype, (c, a, b))

    if op == "cast":
      need(2)
      x = self._need_uop(args[0])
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

    if op == "prove":
      need(1)
      x = self._need_uop(args[0])
      if x.dtype != dtypes.bool:
        raise CompileError(f"line {L}: prove needs a scalar bool, got {x.dtype}")
      node = UOp(Ops.PROVE, dtypes.bool, (x,), L)
      self.checks.append(Check("prove", (x,), {}, L))
      return node

    if op in ("assert", "assertclose"):
      if op == "assert" and len(args) == 1:
        x = self._need_uop(args[0])
        if x.dtype != dtypes.bool:
          raise CompileError(f"line {L}: assert with one argument needs bool, got {x.dtype}")
        node = UOp(Ops.ASSERT, dtypes.bool, (x,), L)
        self.checks.append(Check("assert", (x,), {}, L))
        return node
      need(2)
      a, b = self._need_uop(args[0]), self._need_uop(args[1])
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
  """Parse a Week-1 UIR source string into a type-checked Program."""
  prog = Program(directives=parse_directives(src))
  var_counter = itertools.count()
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
    p = _LineParser(_tokenize(rest, ln), prog.env, ln, name, prog.checks, var_counter)
    node = p.expr()
    if p.peek()[0] is not None:
      raise CompileError(f"line {ln}: trailing tokens")
    prog.env[name] = node
    prog.stmts.append(node)
  return prog
