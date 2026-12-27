"""Week 1 (lecture 1.3): the untyped lambda calculus built on hash-consed UOps.

Uses 0-indexed de Bruijn indices so alpha-equivalent terms are literally the same object (`is`).
Normal-order reduction is top-down (leftmost-outermost), separate from bottom-up `graph_rewrite`.
"""
from __future__ import annotations
import re
import weakref
from uc.uop import Ops, UOp


_nf_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class NonTerminating(Exception):
  pass


def _var(idx: int) -> UOp:
  return UOp(Ops.LAM_VAR, None, (), idx)


def _abs(body: UOp) -> UOp:
  return UOp(Ops.LAM_ABS, None, (body,))


def app(f: UOp, x: UOp) -> UOp:
  return UOp(Ops.LAM_APP, None, (f, x))


_TOK = re.compile(r"\s*([\\λ().]|[A-Za-z_][A-Za-z0-9_]*)")


def parse(src: str) -> UOp:
  """Parse a lambda term ('\\x y. x' or 'λx y. x'), left-associative application, parens."""
  toks: list[str] = []
  pos = 0
  while pos < len(src):
    m = _TOK.match(src, pos)
    if not m:
      if src[pos:].strip() == "":
        break
      raise SyntaxError(f"cannot tokenize lambda term at {src[pos:]!r}")
    toks.append(m.group(1))
    pos = m.end()

  i = 0

  def peek():
    return toks[i] if i < len(toks) else None

  def take():
    nonlocal i
    if i >= len(toks):
      raise SyntaxError("unexpected end of lambda term")
    t = toks[i]
    i += 1
    return t

  def parse_expr(env: list[str]) -> UOp:
    if peek() in ("\\", "λ"):
      take()
      params: list[str] = []
      while peek() not in (".", None):
        params.append(take())
      if not params:
        raise SyntaxError("expected parameter after '\\'")
      if take() != ".":
        raise SyntaxError("expected '.' after lambda parameters")
      body = parse_expr(env + params)
      for _ in params:
        body = _abs(body)
      return body
    return parse_app(env)

  def parse_app(env: list[str]) -> UOp:
    terms: list[UOp] = []
    while peek() not in (None, ")"):
      if peek() in ("\\", "λ"):
        terms.append(parse_expr(env))
        break
      terms.append(parse_atom(env))
    if not terms:
      raise SyntaxError("empty lambda expression")
    out = terms[0]
    for t in terms[1:]:
      out = app(out, t)
    return out

  def parse_atom(env: list[str]) -> UOp:
    t = take()
    if t == "(":
      e = parse_expr(env)
      if take() != ")":
        raise SyntaxError("missing ')'")
      return e
    if t in (")", ".", "\\", "λ"):
      raise SyntaxError(f"unexpected token {t!r}")
    # Search env from innermost binder outward to get 0-based de Bruijn index.
    for dist, name in enumerate(reversed(env)):
      if name == t:
        return _var(dist)
    raise NameError(f"unbound variable {t!r}")

  result = parse_expr([])
  if peek() is not None:
    raise SyntaxError(f"trailing token {peek()!r}")
  return result


def shift(t: UOp, d: int, cutoff: int = 0) -> UOp:
  """Shift free de Bruijn indices >= cutoff by d."""
  if t.op is Ops.LAM_VAR:
    return _var(t.arg + d) if t.arg >= cutoff else t
  if t.op is Ops.LAM_ABS:
    return _abs(shift(t.src[0], d, cutoff + 1))
  return app(shift(t.src[0], d, cutoff), shift(t.src[1], d, cutoff))


def subst(t: UOp, j: int, s: UOp) -> UOp:
  """Capture-avoiding substitution t[j := s]."""
  if t.op is Ops.LAM_VAR:
    return s if t.arg == j else t
  if t.op is Ops.LAM_ABS:
    return _abs(subst(t.src[0], j + 1, shift(s, 1)))
  return app(subst(t.src[0], j, s), subst(t.src[1], j, s))


def _beta_step(t: UOp) -> tuple[UOp, bool]:
  """Single leftmost-outermost (normal-order) beta-reduction step."""
  if t.op is Ops.LAM_VAR:
    return t, False
  if t.op is Ops.LAM_ABS:
    b, stepped = _beta_step(t.src[0])
    return (_abs(b), True) if stepped else (t, False)
  # LAM_APP
  f, x = t.src
  if f.op is Ops.LAM_ABS:
    return shift(subst(f.src[0], 0, shift(x, 1)), -1), True
  f2, stepped = _beta_step(f)
  if stepped:
    return app(f2, x), True
  x2, stepped = _beta_step(x)
  if stepped:
    return app(f, x2), True
  return t, False


def normalize(t: UOp, max_steps: int = 10_000) -> UOp:
  """Reduce a lambda term to normal form using normal-order reduction."""
  cached = _nf_cache.get(t)
  if cached is not None:
    return cached
  cur = t
  for _ in range(max_steps):
    nxt, stepped = _beta_step(cur)
    if not stepped:
      _nf_cache[t] = cur
      _nf_cache[cur] = cur
      return cur
    cur = nxt
  raise NonTerminating(f"did not normalize within {max_steps} steps")


def church(n: int) -> UOp:
  if n < 0:
    raise ValueError(f"Church numeral must be non-negative, got {n}")
  body = _var(0)
  for _ in range(n):
    body = app(_var(1), body)
  return _abs(_abs(body))


def unchurch(t: UOp) -> int:
  nf = normalize(t)
  if nf.op is not Ops.LAM_ABS or nf.src[0].op is not Ops.LAM_ABS:
    raise ValueError(f"not a Church numeral: {nf!r}")
  cur = nf.src[0].src[0]
  count = 0
  while cur.op is Ops.LAM_APP:
    f, x = cur.src
    if not (f.op is Ops.LAM_VAR and f.arg == 1):
      raise ValueError(f"not a Church numeral: {nf!r}")
    count += 1
    cur = x
  if not (cur.op is Ops.LAM_VAR and cur.arg == 0):
    raise ValueError(f"not a Church numeral: {nf!r}")
  return count
