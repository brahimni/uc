"""Weeks 2–3: Bufferization, WAR resolution, LICM, and structured loop linearization.

Produces a Stage 4 `LinearProgram` with explicit `BufferAlloc`s and structured `LoopStmt`s,
shared by both the Python reference interpreter (`interp.py`) and the C99 renderer (`renderer_c.py`).
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import itertools
import os
import sys
from uc.errors import CompileError
from uc.ir import BufferAlloc, ExecScope, MemSpace
from uc.parse import Check, buf_size, chain_root, is_buffer_uop
from uc.symbolic import simplify
from uc.uop import Ops, UOp
from uc.verify import free_syms, verify_stage3_bounds, verify_stage3_program


# ---------------------------------------------------------------------------
# Stage 4 structured loop tree statements
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AllocStmt:
  alloc: BufferAlloc
  init: tuple | None = None


@dataclass(frozen=True)
class CopyStmt:
  dst: BufferAlloc
  src: BufferAlloc


@dataclass(frozen=True)
class LoadStmt:
  out: UOp
  alloc: BufferAlloc
  idx: UOp


@dataclass(frozen=True)
class StoreStmt:
  alloc: BufferAlloc
  idx: UOp
  val: UOp


@dataclass(frozen=True)
class ComputeStmt:
  out: UOp


@dataclass(frozen=True)
class LoopStmt:
  range_uop: UOp
  bound: int
  scope: ExecScope
  body: list


@dataclass(frozen=True)
class AssertStmt:
  args: tuple[UOp, ...]
  line: int


@dataclass(frozen=True)
class AssertCloseStmt:
  a: UOp
  b: UOp
  atol: float
  rtol: float
  line: int


@dataclass(frozen=True)
class AccumStmt:
  acc: UOp
  rop: str
  val: UOp


@dataclass(frozen=True)
class ReduceStmt:
  out: UOp
  init: UOp
  body: list


@dataclass(frozen=True)
class ZeroStmt:
  alloc: BufferAlloc


@dataclass(frozen=True)
class ScatterAddStmt:
  alloc: BufferAlloc
  idx: UOp
  val: UOp


@dataclass(frozen=True)
class IfStmt:
  cond: UOp
  body: list


@dataclass(frozen=True)
class ParReducePlan:
  """Two-stage parallel reduction metadata (Phase 1: per-thread partial, Phase 2: combine + epilogue)."""
  out_alloc: BufferAlloc
  out_size: int
  red_loop: LoopStmt
  red_acc: UOp
  rop: str
  init: UOp
  out_loops: tuple[LoopStmt, ...] = ()
  epilogue: list = ()


@dataclass(frozen=True)
class RegTilePlan:
  """Cache-blocked + register-tiled SGEMM microkernel metadata."""
  mr: int
  nr: int
  bk: int
  bm: int
  bn: int
  M: int
  N: int
  K: int
  a_alloc: BufferAlloc
  b_alloc: BufferAlloc
  c_alloc: BufferAlloc
  a_sm: int
  a_sk: int
  b_sk: int
  b_sn: int
  c_sm: int
  c_sn: int
  acc_uop: UOp
  has_relu: bool = False


Stmt = (
  AllocStmt | CopyStmt | LoadStmt | StoreStmt | ComputeStmt
  | LoopStmt | ReduceStmt | AccumStmt | ZeroStmt | ScatterAddStmt
  | IfStmt | AssertStmt | AssertCloseStmt
)


def _render_stmts(stmts: list[Stmt]) -> str:
  lines: list[str] = []
  names: dict[UOp, str] = {}
  ctr = itertools.count()

  def nm(u: UOp) -> str:
    if u.op is Ops.CONST:
      return repr(u.arg)
    if u not in names:
      names[u] = f"%v{next(ctr)}"
    return names[u]

  def fmt(sl: list[Stmt], indent: str = ""):
    for st in sl:
      if isinstance(st, AllocStmt):
        init_s = f" init={list(st.init)}" if st.init is not None else ""
        lines.append(f"{indent}alloc b{st.alloc.id} {st.alloc.dtype}[{st.alloc.size}]{init_s}")
      elif isinstance(st, CopyStmt):
        lines.append(f"{indent}copy b{st.dst.id} <- b{st.src.id}")
      elif isinstance(st, LoadStmt):
        lines.append(f"{indent}{nm(st.out)} = load b{st.alloc.id}[{nm(st.idx)}]")
      elif isinstance(st, StoreStmt):
        lines.append(f"{indent}store b{st.alloc.id}[{nm(st.idx)}] = {nm(st.val)}")
      elif isinstance(st, ComputeStmt):
        srcs = " ".join(nm(s) for s in st.out.src)
        lines.append(f"{indent}{nm(st.out)} = {st.out.op.name.lower()} {st.out.dtype} {srcs}")
      elif isinstance(st, LoopStmt):
        lines.append(f"{indent}for {nm(st.range_uop)} in 0..{st.bound} ({st.scope.name}):")
        fmt(st.body, indent + "  ")
      elif isinstance(st, ReduceStmt):
        lines.append(f"{indent}{nm(st.out)} = acc {st.out.dtype} init={nm(st.init)}")
        fmt(st.body, indent)
      elif isinstance(st, AccumStmt):
        lines.append(f"{indent}{nm(st.acc)} {st.rop}= {nm(st.val)}")
      elif isinstance(st, ZeroStmt):
        lines.append(f"{indent}zero b{st.alloc.id}")
      elif isinstance(st, ScatterAddStmt):
        lines.append(f"{indent}scatter_add b{st.alloc.id}[{nm(st.idx)}] += {nm(st.val)}")
      elif isinstance(st, IfStmt):
        lines.append(f"{indent}if {nm(st.cond)}:")
        fmt(st.body, indent + "  ")
      elif isinstance(st, AssertStmt):
        args = ", ".join(nm(a) for a in st.args)
        lines.append(f"{indent}assert({args})  # line {st.line}")
      elif isinstance(st, AssertCloseStmt):
        lines.append(f"{indent}assertclose({nm(st.a)}, {nm(st.b)}, atol={st.atol}, rtol={st.rtol})  # line {st.line}")

  fmt(stmts)
  return "\n".join(lines)


@dataclass
class LinearProgram:
  allocs: list[BufferAlloc]
  body: list[Stmt]

  def render(self) -> str:
    return _render_stmts(self.body)


@dataclass
class Kernel:
  name: str
  params: list[BufferAlloc]
  body: list[Stmt]
  par_reduce: ParReducePlan | None = None
  reg_tile: RegTilePlan | None = None
  plan: object | None = None              # GPU GemmPlan / AttentionPlan (uc.opt_gpu): replaces `body`
  # GPU: a second output written inside the kernel's one reduction, (alloc, idx, val, ranges): idx and val are over
  # the output ranges and the reduction's ranges; `ranges` lists them in the stored value's axis order (for a map).
  side: tuple = ()
  # GPU: values of one row stored once per row by a `row` kernel, (alloc, idx, val): idx and val vary only with the
  # row's ranges.  A layernorm's mean and variance, computed inside its normalized output's kernel, stored there for
  # the backward (uc.schedule._row_side_reduces).
  row_side: tuple = ()

  def has_parallel_loop(self) -> bool:
    if self.reg_tile is not None or self.par_reduce is not None:
      return True
    def walk(sl: list) -> bool:
      for st in sl:
        if isinstance(st, LoopStmt):
          if st.scope is ExecScope.PARALLEL or walk(st.body):
            return True
        elif isinstance(st, IfStmt):
          if walk(st.body):
            return True
      return False
    return walk(self.body)

  def render(self) -> str:
    ps = ", ".join(f"b{a.id}:{a.dtype}[{a.size}]" for a in self.params)
    return f"kernel {self.name}({ps}):\n" + _render_stmts(self.body)

  def est_flops(self) -> int:
    if self.plan is not None:
      return self.plan.flops
    def walk(sl: list, mult: int) -> int:
      total = 0
      for st in sl:
        if isinstance(st, LoopStmt):
          total += walk(st.body, mult * st.bound)
        elif isinstance(st, ReduceStmt):
          total += walk(st.body, mult)
        elif isinstance(st, IfStmt):
          total += walk(st.body, mult)
        elif isinstance(st, AccumStmt) and st.acc.dtype.is_float:
          total += mult
        elif isinstance(st, ComputeStmt) and st.out.dtype.is_float:
          total += mult
      return total
    return walk(self.body, 1)

  def est_bytes(self) -> int:
    seen: set[int] = set()
    total = 0
    for p in self.params:
      if p.id not in seen:
        seen.add(p.id)
        total += p.nbytes
    return total


# ---------------------------------------------------------------------------
# Structural helpers
# ---------------------------------------------------------------------------
def _unpack_end(end_uop: UOp) -> tuple[list[tuple[UOp, ...]], list[UOp], UOp]:
  """Return (levels_outer_to_inner, stores_oldest_first, root) for an outermost END."""
  levels: list[tuple[UOp, ...]] = []
  cur = end_uop
  while cur.op is Ops.END:
    levels.append(cur.src[1:])
    cur = cur.src[0]
  stores: list[UOp] = []
  while cur.op is Ops.STORE:
    stores.append(cur)
    cur = cur.src[0]
  stores.reverse()
  return levels, stores, cur


def _subst_node_once(root: UOp, old_u: UOp, new_u: UOp, stop_at: set[UOp]) -> UOp:
  """Iteratively replace `old_u` with `new_u` inside the subgraph rooted at `root`, stopping at `stop_at`."""
  if root is old_u:
    return new_u
  cache: dict[UOp, UOp] = {old_u: new_u}
  stack: list[tuple[UOp, bool]] = [(root, False)]
  while stack:
    node, expanded = stack.pop()
    if node in cache:
      continue
    if node in stop_at:
      cache[node] = node
      continue
    if expanded:
      new_src = tuple(cache[s] for s in node.src)
      if all(a is b for a, b in zip(new_src, node.src)):
        cache[node] = node
      else:
        cache[node] = UOp(node.op, node.dtype, new_src, node.arg)
      continue
    stack.append((node, True))
    for s in reversed(node.src):
      if s not in cache:
        stack.append((s, False))
  return cache[root]


def _subst_global(checks: list[Check], mapping: dict[UOp, UOp]) -> list[Check]:
  """Iteratively substitute UOp nodes across all checks."""
  if not mapping:
    return checks
  cache: dict[UOp, UOp] = dict(mapping)

  def rw(root: UOp) -> UOp:
    if root in cache:
      return cache[root]
    stack: list[tuple[UOp, bool]] = [(root, False)]
    while stack:
      node, expanded = stack.pop()
      if node in cache:
        continue
      if expanded:
        new_src = tuple(cache[s] for s in node.src)
        if all(a is b for a, b in zip(new_src, node.src)):
          cache[node] = node
        else:
          cache[node] = UOp(node.op, node.dtype, new_src, node.arg)
        continue
      stack.append((node, True))
      for s in reversed(node.src):
        if s not in cache:
          stack.append((s, False))
    return cache[root]

  return [Check(c.op, tuple(rw(a) for a in c.args), c.kw, c.line) for c in checks]


def _reachable(roots: list[UOp]) -> set[UOp]:
  seen: set[UOp] = set()
  stack = list(roots)
  while stack:
    n = stack.pop()
    if n in seen:
      continue
    seen.add(n)
    stack.extend(n.src)
  return seen


def _classify_graph(checks: list[Check]):
  """Classify live buffer versions into top-level mutations, internal END chains, and external nodes."""
  roots = [a for c in checks for a in c.args]
  nodes = _reachable(roots)

  # Direct END children (directly nested ENDs) and STORE nodes on END chains
  nested_ends: set[UOp] = set()
  end_stores: set[UOp] = set()
  top_ends: list[UOp] = []

  for n in nodes:
    if n.op is Ops.END and n.src[0].op is Ops.END:
      nested_ends.add(n.src[0])

  for n in nodes:
    if n.op is Ops.END and n not in nested_ends:
      top_ends.append(n)
      _, stores, _ = _unpack_end(n)
      end_stores.update(stores)

  top_muts: list[UOp] = list(top_ends)
  for n in nodes:
    if n.op is Ops.STORE and n not in end_stores:
      top_muts.append(n)

  return nodes, top_ends, nested_ends, end_stores, top_muts


def _mut_base(m: UOp) -> UOp:
  """The previous top-level buffer version overwritten by top-level mutation `m`."""
  if m.op is Ops.END:
    return chain_root(m)
  return m.src[0]


def _clone_mut_with_base(m: UOp, old_base: UOp, new_base: UOp) -> UOp:
  """Rewrite top-level mutation `m` (and its own END/STORE chain) to mutate `new_base` instead of `old_base`."""
  if m.op is Ops.STORE:
    # Stop rewriting at other buffer versions except old_base (only replace index/value uses of old_base?
    # Note: a STORE's idx/val may contain LOAD(old_base, ...) -> also redirect that to new_base!)
    stop: set[UOp] = set()
    seen: set[UOp] = set()
    stack = [m.src[1], m.src[2]]
    while stack:
      x = stack.pop()
      if x in seen:
        continue
      seen.add(x)
      if is_buffer_uop(x):
        if x is not old_base:
          stop.add(x)
        continue
      stack.extend(x.src)
    new_idx = _subst_node_once(m.src[1], old_base, new_base, stop)
    new_val = _subst_node_once(m.src[2], old_base, new_base, stop)
    return UOp(Ops.STORE, m.dtype, (new_base, new_idx, new_val), m.arg)

  # Outermost END: rewrite the entire structural chain (stores + nested ENDs) and any LOAD(old_base, ...) inside it.
  levels, stores, root = _unpack_end(m)
  assert root is old_base
  # Any other buffer version reachable from store idx/val is a stop node so we don't rewrite unrelated chains.
  chain_set = set(stores)
  stop = set()
  seen = set()
  for st in stores:
    stack = [st.src[1], st.src[2]]
    while stack:
      x = stack.pop()
      if x in seen:
        continue
      seen.add(x)
      if is_buffer_uop(x):
        if x is not old_base and x not in chain_set:
          stop.add(x)
        continue
      stack.extend(x.src)

  # Rebuild stores in order, mapping old_base -> new_base and old s_k -> new s_k
  smap: dict[UOp, UOp] = {old_base: new_base}
  cache: dict[UOp, UOp] = {old_base: new_base}

  def rw_scalar(u: UOp) -> UOp:
    if u in cache:
      return cache[u]
    st_stack: list[tuple[UOp, bool]] = [(u, False)]
    while st_stack:
      nd, exp = st_stack.pop()
      if nd in cache:
        continue
      if nd in stop:
        cache[nd] = nd
        continue
      if exp:
        ns = tuple(cache[s] for s in nd.src)
        cache[nd] = nd if all(a is b for a, b in zip(ns, nd.src)) else UOp(nd.op, nd.dtype, ns, nd.arg)
        continue
      st_stack.append((nd, True))
      for s in reversed(nd.src):
        if s not in cache:
          st_stack.append((s, False))
    return cache[u]

  cur = new_base
  for st in stores:
    new_idx = rw_scalar(st.src[1])
    new_val = rw_scalar(st.src[2])
    cur = UOp(Ops.STORE, st.dtype, (cur, new_idx, new_val), st.arg)
    smap[st] = cur
    cache[st] = cur

  for rngs in reversed(levels):
    cur = UOp(Ops.END, cur.dtype, (cur, *rngs))
  return cur


# ---------------------------------------------------------------------------
# Fork & WAR-cycle resolution -> BufferAllocs
# ---------------------------------------------------------------------------
def _resolve_forks_and_war(checks: list[Check], copy_counter) -> tuple[list[Check], dict[UOp, BufferAlloc], list[BufferAlloc]]:
  """Insert COPY nodes until every version has <= 1 mutating successor and top-level data+WAR graph is acyclic."""

  # Step 1: resolve forks (multiple top-level mutations starting from the same version)
  while True:
    nodes, top_ends, nested_ends, end_stores, top_muts = _classify_graph(checks)
    by_base: dict[UOp, list[UOp]] = {}
    for m in top_muts:
      b = _mut_base(m)
      by_base.setdefault(b, []).append(m)

    # Deterministic order: sort by node _id
    fork_base = None
    for b in sorted(by_base, key=lambda u: u._id):
      if len(by_base[b]) > 1:
        fork_base = b
        break
    if fork_base is None:
      break
    muts = sorted(by_base[fork_base], key=lambda u: u._id)
    # Keep muts[0] in place; clone muts[1:] onto fresh COPY nodes.
    mapping: dict[UOp, UOp] = {}
    for m in muts[1:]:
      cnode = UOp(Ops.COPY, fork_base.dtype, (fork_base,), next(copy_counter))
      mapping[m] = _clone_mut_with_base(m, fork_base, cnode)
    checks = _subst_global(checks, mapping)

  # Step 2: resolve WAR cycles at the top level by copying the base of a cycle mutation
  while True:
    nodes, top_ends, nested_ends, end_stores, top_muts = _classify_graph(checks)
    next_mut: dict[UOp, UOp] = {}
    for m in top_muts:
      next_mut[_mut_base(m)] = m

    # Build top-level dependency graph over ALL top-level items:
    # BUFFER, COPY, top_muts, and top-level LOADs (outside END bodies).
    end_internal_loads: set[UOp] = set()
    end_ext_buf_reads: dict[UOp, set[UOp]] = {}
    for e in top_ends:
      _, stores, root = _unpack_end(e)
      chain_set = set(stores)
      ext_reads: set[UOp] = set()
      seen: set[UOp] = set()
      for st in stores:
        stack = [st.src[1], st.src[2]]
        while stack:
          x = stack.pop()
          if x in seen:
            continue
          seen.add(x)
          if x.op is Ops.LOAD:
            end_internal_loads.add(x)
            b = x.src[0]
            if b is not root and b not in chain_set:
              ext_reads.add(b)
            stack.append(x.src[1])
          elif is_buffer_uop(x):
            continue
          else:
            stack.extend(x.src)
      end_ext_buf_reads[e] = ext_reads

    # Identify top-level schedulable units
    top_items: set[UOp] = set()
    for n in nodes:
      if n.op in (Ops.BUFFER, Ops.COPY) or n in top_muts:
        top_items.add(n)
      elif n.op is Ops.LOAD and n not in end_internal_loads:
        top_items.add(n)

    # Helper: nearest top-level producers of a UOp (walking through non-top scalar/load/nested ops)
    def top_deps_of_scalar(u: UOp, exclude_set: set[UOp] | None = None) -> set[UOp]:
      res: set[UOp] = set()
      seen: set[UOp] = set()
      stack = [u]
      while stack:
        x = stack.pop()
        if x in seen:
          continue
        seen.add(x)
        if exclude_set and x in exclude_set:
          continue
        if x in top_items:
          res.add(x)
          continue
        if x.op is Ops.RANGE:
          continue
        stack.extend(x.src)
      return res

    deps: dict[UOp, set[UOp]] = {it: set() for it in top_items}
    war_muts: set[UOp] = set()  # mutations that receive at least one WAR edge

    for it in top_items:
      if it.op is Ops.BUFFER:
        continue
      if it.op is Ops.COPY:
        b = it.src[0]
        deps[it].add(b)
        if b in next_mut and next_mut[b] is not it:
          deps[next_mut[b]].add(it)
          war_muts.add(next_mut[b])
      elif it.op is Ops.LOAD:
        b = it.src[0]
        deps[it].add(b)
        deps[it].update(top_deps_of_scalar(it.src[1]))
        if b in next_mut:
          deps[next_mut[b]].add(it)
          war_muts.add(next_mut[b])
      elif it.op is Ops.STORE:
        b = it.src[0]
        deps[it].add(b)
        deps[it].update(top_deps_of_scalar(it.src[1]))
        deps[it].update(top_deps_of_scalar(it.src[2]))
      elif it.op is Ops.END:
        _, stores, root = _unpack_end(it)
        chain_set = set(stores)
        deps[it].add(root)
        for st in stores:
          deps[it].update(top_deps_of_scalar(st.src[1], chain_set))
          deps[it].update(top_deps_of_scalar(st.src[2], chain_set))
        # External buffer reads inside the loop must finish before any mutation overwrites those versions.
        for eb in end_ext_buf_reads.get(it, ()):
          if eb in next_mut and next_mut[eb] is not it:
            deps[next_mut[eb]].add(it)
            war_muts.add(next_mut[eb])

    # Check acyclicity with Kahn's algorithm
    users: dict[UOp, list[UOp]] = {it: [] for it in top_items}
    indeg: dict[UOp, int] = {it: 0 for it in top_items}
    for it, ds in deps.items():
      for d in ds:
        if d in top_items and d is not it:
          users[d].append(it)
          indeg[it] += 1

    q = deque(sorted((it for it, k in indeg.items() if k == 0), key=lambda u: u._id))
    visited = 0
    while q:
      u = q.popleft()
      visited += 1
      for v in users[u]:
        indeg[v] -= 1
        if indeg[v] == 0:
          q.append(v)

    if visited == len(top_items):
      break

    # Cycle detected! Break it by copying the base of a remaining mutation with a WAR edge.
    remaining = sorted((it for it, k in indeg.items() if k > 0), key=lambda u: u._id)
    victim = None
    for it in remaining:
      if it in war_muts and it in top_muts:
        victim = it
        break
    if victim is None:
      raise CompileError("cyclic data dependence in buffer operations")
    base = _mut_base(victim)
    cnode = UOp(Ops.COPY, base.dtype, (base,), next(copy_counter))
    new_victim = _clone_mut_with_base(victim, base, cnode)
    checks = _subst_global(checks, {victim: new_victim})

  # Step 3: Assign BufferAlloc IDs cleanly
  nodes, top_ends, nested_ends, end_stores, top_muts = _classify_graph(checks)
  alloc_of: dict[UOp, BufferAlloc] = {}
  allocs: list[BufferAlloc] = []
  aid_ctr = itertools.count()

  def get_alloc(u: UOp) -> BufferAlloc:
    if u in alloc_of:
      return alloc_of[u]
    if u.op is Ops.BUFFER:
      _, size, _ = u.arg
      a = BufferAlloc(next(aid_ctr), size, u.dtype, device="CPU:0", space=MemSpace.GLOBAL)
      alloc_of[u] = a
      allocs.append(a)
      return a
    if u.op is Ops.COPY:
      size = buf_size(u.src[0])
      a = BufferAlloc(next(aid_ctr), size, u.dtype, device="CPU:0", space=MemSpace.GLOBAL)
      alloc_of[u] = a
      allocs.append(a)
      return a
    if u.op is Ops.STORE:
      a = get_alloc(u.src[0])
      alloc_of[u] = a
      return a
    if u.op is Ops.END:
      a = get_alloc(u.src[0])
      alloc_of[u] = a
      return a
    raise CompileError(f"cannot assign BufferAlloc to {u!r}")

  for n in sorted(nodes, key=lambda u: u._id):
    if is_buffer_uop(n):
      get_alloc(n)

  return checks, alloc_of, allocs


# ---------------------------------------------------------------------------
# Hierarchical scope-aware emitter (LICM + nested loops)
# ---------------------------------------------------------------------------
def _linearize_impl(checks: list[Check]) -> LinearProgram:
  # Simplify check operands first (sound rewrites preserve structural END/STORE chains)
  simp_checks = [Check(c.op, tuple(simplify(a) for a in c.args), c.kw, c.line) for c in checks]

  # Post-simplification bounds verification on all live LOAD/STORE nodes
  verify_stage3_bounds([a for c in simp_checks for a in c.args])

  copy_counter = itertools.count()
  simp_checks, alloc_of, allocs = _resolve_forks_and_war(simp_checks, copy_counter)

  nodes, top_ends, nested_ends, end_stores, top_muts = _classify_graph(simp_checks)
  top_end_set = set(top_ends)
  next_mut: dict[UOp, UOp] = {_mut_base(m): m for m in top_muts}

  # Collect internal loads of every outermost END
  end_internal_loads: dict[UOp, set[UOp]] = {}
  all_end_internal_loads: set[UOp] = set()
  end_ext_buf_reads: dict[UOp, set[UOp]] = {}
  for e in top_ends:
    _, stores, root = _unpack_end(e)
    chain_set = set(stores)
    iloads: set[UOp] = set()
    ext_reads: set[UOp] = set()
    seen: set[UOp] = set()
    for st in stores:
      stack = [st.src[1], st.src[2]]
      while stack:
        x = stack.pop()
        if x in seen:
          continue
        seen.add(x)
        if x.op is Ops.LOAD:
          iloads.add(x)
          b = x.src[0]
          if b is not root and b not in chain_set:
            ext_reads.add(b)
          stack.append(x.src[1])
        elif is_buffer_uop(x):
          continue
        else:
          stack.extend(x.src)
    end_internal_loads[e] = iloads
    all_end_internal_loads.update(iloads)
    end_ext_buf_reads[e] = ext_reads

  # Top-level items: BUFFER, COPY, top_muts, top-level LOADs (not inside END)
  top_items: set[UOp] = set()
  for n in nodes:
    if n.op in (Ops.BUFFER, Ops.COPY) or n in top_muts:
      top_items.add(n)
    elif n.op is Ops.LOAD and n not in all_end_internal_loads:
      top_items.add(n)

  def top_deps_of_scalar(u: UOp, exclude_set: set[UOp] | None = None) -> set[UOp]:
    res: set[UOp] = set()
    seen: set[UOp] = set()
    stack = [u]
    while stack:
      x = stack.pop()
      if x in seen:
        continue
      seen.add(x)
      if exclude_set and x in exclude_set:
        continue
      if x in top_items:
        res.add(x)
        continue
      if x.op is Ops.RANGE:
        continue
      stack.extend(x.src)
    return res

  deps: dict[UOp, set[UOp]] = {it: set() for it in top_items}
  for it in top_items:
    if it.op is Ops.BUFFER:
      continue
    if it.op is Ops.COPY:
      b = it.src[0]
      deps[it].add(b)
      if b in next_mut and next_mut[b] is not it:
        deps[next_mut[b]].add(it)
    elif it.op is Ops.LOAD:
      b = it.src[0]
      deps[it].add(b)
      deps[it].update(top_deps_of_scalar(it.src[1]))
      if b in next_mut:
        deps[next_mut[b]].add(it)
    elif it.op is Ops.STORE:
      deps[it].add(it.src[0])
      deps[it].update(top_deps_of_scalar(it.src[1]))
      deps[it].update(top_deps_of_scalar(it.src[2]))
    elif it.op is Ops.END:
      _, stores, root = _unpack_end(it)
      chain_set = set(stores)
      deps[it].add(root)
      for st in stores:
        deps[it].update(top_deps_of_scalar(st.src[1], chain_set))
        deps[it].update(top_deps_of_scalar(st.src[2], chain_set))
      for eb in end_ext_buf_reads[it]:
        if eb in next_mut and next_mut[eb] is not it:
          deps[next_mut[eb]].add(it)

  users: dict[UOp, list[UOp]] = {it: [] for it in top_items}
  indeg: dict[UOp, int] = {it: 0 for it in top_items}
  for it, ds in deps.items():
    for d in ds:
      if d in top_items and d is not it:
        users[d].append(it)
        indeg[it] += 1

  # Kahn's topological sort over top-level items (deterministic by _id)
  q = deque(sorted((it for it, k in indeg.items() if k == 0), key=lambda u: u._id))
  top_order: list[UOp] = []
  while q:
    u = q.popleft()
    top_order.append(u)
    for v in sorted(users[u], key=lambda x: x._id):
      indeg[v] -= 1
      if indeg[v] == 0:
        q.append(v)

  if len(top_order) != len(top_items):
    raise CompileError("internal error: cyclic top-level schedule after WAR resolution")

  # Compute emitted statements
  body: list[Stmt] = []
  emitted_vals: set[UOp] = set()

  def emit_scalar_into(u: UOp, out_list: list[Stmt], env_emitted: set[UOp],
                       allowed_ranges: set[UOp], active_allocs: dict[UOp, BufferAlloc]):
    """Emit pure scalar/CONST/LOAD computations needed by u into out_list if not yet in env_emitted."""
    if u in env_emitted or u.op in (Ops.CONST, Ops.RANGE):
      return
    stack: list[tuple[UOp, bool]] = [(u, False)]
    while stack:
      node, expanded = stack.pop()
      if node in env_emitted or node.op in (Ops.CONST, Ops.RANGE) or is_buffer_uop(node):
        continue
      if expanded:
        if node.op is Ops.LOAD:
          out_list.append(LoadStmt(node, active_allocs[node.src[0]], node.src[1]))
        else:
          out_list.append(ComputeStmt(node))
        env_emitted.add(node)
        continue
      stack.append((node, True))
      if node.op is Ops.LOAD:
        if node.src[1] not in env_emitted and node.src[1].op not in (Ops.CONST, Ops.RANGE):
          stack.append((node.src[1], False))
      else:
        for s in reversed(node.src):
          if s not in env_emitted and s.op not in (Ops.CONST, Ops.RANGE) and not is_buffer_uop(s):
            stack.append((s, False))

  def emit_end_nest(e: UOp):
    """Emit an outermost END loop nest with LICM (hoisting loop-invariant loads & computes)."""
    levels, stores, root = _unpack_end(e)
    all_ranges: list[UOp] = [r for rngs in levels for r in rngs]
    all_ranges_set = set(all_ranges)
    chain_set = set(stores)
    mut_versions = chain_set | {root}

    # Gather all scalar & LOAD nodes needed inside the END body
    needed: set[UOp] = set()
    stack: list[UOp] = []
    for st in stores:
      stack.append(st.src[1])
      stack.append(st.src[2])
    while stack:
      x = stack.pop()
      if x in needed or x in emitted_vals or x.op in (Ops.CONST, Ops.RANGE) or is_buffer_uop(x):
        continue
      needed.add(x)
      if x.op is Ops.LOAD:
        stack.append(x.src[1])
      else:
        stack.extend(x.src)

    # Compute the required range set (depth-indexed) for every node in `needed`.
    # A LOAD of a buffer mutated by this loop nest depends on ALL ranges of the nest
    # (never hoist loop-carried loads, even after simplification removes index dependence!).
    depth_of: dict[UOp, int] = {r: idx for idx, r in enumerate(all_ranges)}
    req_depth: dict[UOp, int] = {}

    def calc_depth(u: UOp) -> int:
      if u in req_depth:
        return req_depth[u]
      if u in emitted_vals or u.op is Ops.CONST:
        return -1
      if u.op is Ops.RANGE:
        return depth_of.get(u, -1)
      if u.op is Ops.LOAD:
        d = calc_depth(u.src[1])
        if u.src[0] in mut_versions:
          # Loop-carried load: stays at innermost depth so it sees current buffer contents.
          d = max(d, len(all_ranges) - 1)
        req_depth[u] = d
        return d
      d = -1
      for s in u.src:
        d = max(d, calc_depth(s))
      req_depth[u] = d
      return d

    for x in needed:
      calc_depth(x)

    # Group nodes by their required loop depth (-1 = hoist before outermost loop)
    by_depth: dict[int, list[UOp]] = {d: [] for d in range(-1, len(all_ranges))}
    for x in needed:
      by_depth[req_depth[x]].append(x)

    def topo_order_subset(items: list[UOp]) -> list[UOp]:
      item_set = set(items)
      local_in: dict[UOp, int] = {x: 0 for x in items}
      local_users: dict[UOp, list[UOp]] = {x: [] for x in items}
      for x in items:
        srcs = (x.src[1],) if x.op is Ops.LOAD else x.src
        for s in srcs:
          if s in item_set:
            local_users[s].append(x)
            local_in[x] += 1
      lq = deque(sorted((x for x, k in local_in.items() if k == 0), key=lambda u: u._id))
      out: list[UOp] = []
      while lq:
        u = lq.popleft()
        out.append(u)
        for v in sorted(local_users[u], key=lambda n: n._id):
          local_in[v] -= 1
          if local_in[v] == 0:
            lq.append(v)
      return out

    def emit_node_list(items: list[UOp], out_list: list[Stmt], env_emitted: set[UOp]):
      for node in topo_order_subset(items):
        if node in env_emitted:
          continue
        if node.op is Ops.LOAD:
          out_list.append(LoadStmt(node, alloc_of[node.src[0]], node.src[1]))
        else:
          out_list.append(ComputeStmt(node))
        env_emitted.add(node)

    # Emit depth -1 (completely loop-invariant) into top-level body
    emit_node_list(by_depth[-1], body, emitted_vals)

    # Recursively build nested LoopStmt tree
    def build_level(depth: int, outer_emitted: set[UOp]) -> list[Stmt]:
      r = all_ranges[depth]
      n_bound = r.arg[0]
      scope = r.arg[2] if len(r.arg) >= 3 else ExecScope.SERIAL
      env_emitted = set(outer_emitted)
      stmts: list[Stmt] = []
      emit_node_list(by_depth[depth], stmts, env_emitted)
      if depth + 1 < len(all_ranges):
        stmts.extend(build_level(depth + 1, env_emitted))
      else:
        # Innermost body: emit stores sequentially ( respecting intra-chain WAR )
        for st in stores:
          stmts.append(StoreStmt(alloc_of[st], st.src[1], st.src[2]))
      return [LoopStmt(r, n_bound, scope, stmts)]

    body.extend(build_level(0, emitted_vals))

  # Step 4: Emit top-level items in valid topological order
  for it in top_order:
    if it.op is Ops.BUFFER:
      _, _, init = it.arg
      body.append(AllocStmt(alloc_of[it], init))
    elif it.op is Ops.COPY:
      body.append(CopyStmt(alloc_of[it], alloc_of[it.src[0]]))
    elif it.op is Ops.LOAD:
      emit_scalar_into(it.src[1], body, emitted_vals, set(), alloc_of)
      body.append(LoadStmt(it, alloc_of[it.src[0]], it.src[1]))
      emitted_vals.add(it)
    elif it.op is Ops.STORE:
      emit_scalar_into(it.src[1], body, emitted_vals, set(), alloc_of)
      emit_scalar_into(it.src[2], body, emitted_vals, set(), alloc_of)
      body.append(StoreStmt(alloc_of[it], it.src[1], it.src[2]))
    elif it.op is Ops.END:
      emit_end_nest(it)

  # Step 5: Emit checks (wrapping any check with open RANGEs in nested LoopStmts)
  syms = free_syms([a for c in simp_checks for a in c.args])
  for chk in simp_checks:
    rngs = sorted(
      {s for a in chk.args for s in syms[a] if s.op is Ops.RANGE},
      key=lambda r: r.arg[1],
    )
    if not rngs:
      for a in chk.args:
        emit_scalar_into(a, body, emitted_vals, set(), alloc_of)
      if chk.op == "assert":
        body.append(AssertStmt(chk.args, chk.line))
      else:
        body.append(
          AssertCloseStmt(chk.args[0], chk.args[1], chk.kw.get("atol", 1e-5), chk.kw.get("rtol", 1e-5), chk.line)
        )
    else:
      # Hoist invariant subexpressions outside the assertion loop
      depth_of = {r: idx for idx, r in enumerate(rngs)}
      needed: set[UOp] = set()
      stack = list(chk.args)
      while stack:
        x = stack.pop()
        if x in needed or x in emitted_vals or x.op in (Ops.CONST, Ops.RANGE) or is_buffer_uop(x):
          continue
        needed.add(x)
        if x.op is Ops.LOAD:
          stack.append(x.src[1])
        else:
          stack.extend(x.src)

      req_d: dict[UOp, int] = {}

      def cd(u: UOp) -> int:
        if u in req_d:
          return req_d[u]
        if u in emitted_vals or u.op is Ops.CONST:
          return -1
        if u.op is Ops.RANGE:
          return depth_of.get(u, -1)
        srcs = (u.src[1],) if u.op is Ops.LOAD else u.src
        d = max((cd(s) for s in srcs), default=-1)
        req_d[u] = d
        return d

      for x in needed:
        cd(x)
      by_d: dict[int, list[UOp]] = {d: [] for d in range(-1, len(rngs))}
      for x in needed:
        by_d[req_d[x]].append(x)

      def emit_chk_nodes(items: list[UOp], out_list: list[Stmt], env_em: set[UOp]):
        iset = set(items)
        lin = {x: 0 for x in items}
        lusers: dict[UOp, list[UOp]] = {x: [] for x in items}
        for x in items:
          srcs = (x.src[1],) if x.op is Ops.LOAD else x.src
          for s in srcs:
            if s in iset:
              lusers[s].append(x)
              lin[x] += 1
        lq = deque(sorted((x for x, k in lin.items() if k == 0), key=lambda u: u._id))
        while lq:
          nd = lq.popleft()
          if nd not in env_em:
            if nd.op is Ops.LOAD:
              out_list.append(LoadStmt(nd, alloc_of[nd.src[0]], nd.src[1]))
            else:
              out_list.append(ComputeStmt(nd))
            env_em.add(nd)
          for v in sorted(lusers[nd], key=lambda u: u._id):
            lin[v] -= 1
            if lin[v] == 0:
              lq.append(v)

      emit_chk_nodes(by_d[-1], body, emitted_vals)

      def build_chk_level(depth: int, outer_em: set[UOp]) -> list[Stmt]:
        r = rngs[depth]
        env_em = set(outer_em)
        stmts: list[Stmt] = []
        emit_chk_nodes(by_d[depth], stmts, env_em)
        if depth + 1 < len(rngs):
          stmts.extend(build_chk_level(depth + 1, env_em))
        else:
          if chk.op == "assert":
            stmts.append(AssertStmt(chk.args, chk.line))
          else:
            stmts.append(
              AssertCloseStmt(chk.args[0], chk.args[1], chk.kw.get("atol", 1e-5), chk.kw.get("rtol", 1e-5), chk.line)
            )
        return [LoopStmt(r, r.arg[0], r.arg[2], stmts)]

      body.extend(build_chk_level(0, emitted_vals))

  prog = LinearProgram(allocs=allocs, body=body)
  verify_stage3_program(prog)
  if int(os.environ.get("DEBUG", "0")) >= 1:
    print("=== DEBUG=1 LinearProgram ===", file=sys.stderr)
    print(prog.render(), file=sys.stderr)
  return prog


def linearize(checks: list[Check]) -> LinearProgram:
  return _linearize_impl(checks)
