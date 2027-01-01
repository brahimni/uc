"""Week 11: `@jit` capture and replay.

First call for a given (input shapes, dtypes, devices, static args) signature traces,
schedules, optimizes, and compiles the kernels into a `ReplayPlan`.
Subsequent calls bind the new input Buffer pointers directly into the captured plan
and replay the compiled kernels with zero scheduling, zero rangeify, and
`stats.compiles == 0`.

Tensors the function reads without taking them as arguments (weights, optimizer state) are bound by *owner*: at
capture, each such buffer remembers the Tensors that held it, and every replay reads those Tensors' current buffers.
`assign` gives a Tensor a new buffer (the old one stays valid for lazy graphs), so a snapshot of the buffer would
replay stale weights after every optimizer step.  A buffer no live Tensor holds is a true constant and stays captured.
Writes the function makes without returning them (rebinding `p.grad`) are not replayed: return them instead.
"""
from __future__ import annotations
from dataclasses import dataclass
import functools
import gc
import itertools
import weakref
import os
import numpy as np
from uc.ir import BufferAlloc, MemSpace
from uc.runtime import backend_for
from uc import schedule as schedule_mod
from uc.schedule import Buffer, normalize_device
from uc.tensor import Tensor

_replay_alloc_ctr = itertools.count(1_000_000_000)


@dataclass
class _ReplayStep:
  device: str
  compiled_kernels: list
  arena: object | None
  intermediate_views: list[tuple[int, object]]
  output_specs: list[tuple[int, int, object]]  # (alloc_id, size, st_dt)


@dataclass
class _ReplayPlan:
  steps: list[_ReplayStep]
  input_bindings: list[tuple[int, int]]        # (alloc_id, input_slot_idx)
  const_bufs: dict[int, object]            # captured constant/weight arrays by alloc_id
  owners: dict[int, list]                  # alloc_id -> weakrefs to the Tensors that held it at capture
  out_template: object                         # structure describing reconstructed return value
  out_specs: dict | None = None                # alloc_id -> (backend, size, dtype, device) of every step's outputs


class _ReplayBufs(dict):
  """One replay's buffers, resolved as the kernels first ask for them (dict.__missing__): a weight from the Tensor
  that holds it now (else the captured constant), an output freshly allocated -- a new array per replay, so callers
  holding several outputs never alias.  The first kernel is launched after a lookup or two rather than after the
  whole map is built: on the GPU, building it (~150 gradient buffers a GPT-2 micro-step) left the GPU idle at the
  start of every training step."""
  __slots__ = ("plan",)

  def __missing__(self, aid):                     # the eager map's precedence: outputs, then owners, then constants
    plan = self.plan
    spec = plan.out_specs.get(aid)
    if spec is not None:
      be, sz, st_dt, device = spec
      v = self[aid] = be.alloc(sz, st_dt, device)
      return v
    for r in plan.owners.get(aid, ()):
      t = r()
      if t is None:
        continue
      if t._buf is None:
        t.realize()
      v = self[aid] = t._buf.data
      return v
    v = self[aid] = plan.const_bufs[aid]          # KeyError: not a buffer of this plan
    return v


def _extract_tensors(obj, out: list[Tensor]) -> None:
  if isinstance(obj, Tensor):
    out.append(obj)
  elif isinstance(obj, (tuple, list)):
    for x in obj:
      _extract_tensors(x, out)
  elif isinstance(obj, dict):
    for x in obj.values():
      _extract_tensors(x, out)


def _static_key(obj):
  if isinstance(obj, Tensor):
    return ("T", obj.shape, obj.dtype, normalize_device(obj.device) if not isinstance(obj.device, tuple) else obj.device)
  if isinstance(obj, tuple):
    return ("tup", tuple(_static_key(x) for x in obj))
  if isinstance(obj, list):
    return ("lst", tuple(_static_key(x) for x in obj))
  if isinstance(obj, dict):
    return ("dct", tuple((k, _static_key(v)) for k, v in sorted(obj.items())))
  hash(obj)  # raises TypeError if unhashable -> caller falls back to uncached
  return ("val", type(obj).__name__, obj)


def _build_out_template(obj, input_id_to_slot: dict[int, int], produced_ids: set[int]):
  if isinstance(obj, Tensor):
    assert obj._buf is not None
    aid = obj._buf.alloc.id
    if aid in produced_ids:
      return ("prod", aid, obj.shape, obj.dtype, obj.device)
    if aid in input_id_to_slot:
      return ("inp", input_id_to_slot[aid])
    return ("const", obj._buf, obj.shape, obj.device)
  if isinstance(obj, tuple):
    return ("tup", tuple(_build_out_template(x, input_id_to_slot, produced_ids) for x in obj))
  if isinstance(obj, list):
    return ("lst", [_build_out_template(x, input_id_to_slot, produced_ids) for x in obj])
  if isinstance(obj, dict):
    return ("dct", {k: _build_out_template(v, input_id_to_slot, produced_ids) for k, v in obj.items()})
  return ("raw", obj)


def _materialize_output(tpl, buf_map: dict[int, object], inputs: list[Tensor]):
  tag = tpl[0]
  if tag == "prod":
    _, aid, shape, dtype, device = tpl
    arr = buf_map[aid]
    alloc = BufferAlloc(next(_replay_alloc_ctr), arr.size, dtype, device=normalize_device(device), space=MemSpace.GLOBAL)
    buf = Buffer(alloc, arr, normalize_device(device))
    return Tensor._from_buf(buf, shape, device)
  if tag == "inp":
    return inputs[tpl[1]]
  if tag == "const":
    _, buf, shape, device = tpl
    return Tensor._from_buf(buf, shape, device)
  if tag == "tup":
    return tuple(_materialize_output(x, buf_map, inputs) for x in tpl[1])
  if tag == "lst":
    return [_materialize_output(x, buf_map, inputs) for x in tpl[1]]
  if tag == "dct":
    return {k: _materialize_output(v, buf_map, inputs) for k, v in tpl[1].items()}
  return tpl[1]


def jit(fn):
  """Decorator that captures compiled kernels on first call per signature and replays them."""
  cache: dict = {}

  @functools.wraps(fn)
  def wrapped(*args, **kwargs):
    if os.environ.get("UC_BACKEND", "c") != "c":
      return fn(*args, **kwargs)

    inputs: list[Tensor] = []
    _extract_tensors((args, kwargs), inputs)

    # Skip capture for sharded tensors or active autograd graphs
    if any(t._placement is not None for t in inputs):
      return fn(*args, **kwargs)
    if Tensor._grad_enabled and any(t.requires_grad for t in inputs):
      return fn(*args, **kwargs)

    try:
      key = (_static_key(args), _static_key(kwargs))
    except TypeError:
      return fn(*args, **kwargs)

    plan = cache.get(key)
    if plan is not None:
      for t in inputs:
        if t._buf is None:
          t.realize()
      buf_map = _ReplayBufs()
      buf_map.plan = plan
      for aid, slot in plan.input_bindings:
        buf_map[aid] = inputs[slot]._buf.data
      for step in plan.steps:
        be = backend_for(step.device)
        buf_map.update(step.intermediate_views)
        for ck in step.compiled_kernels:
          be.exec_kernel(ck, buf_map)
      return _materialize_output(plan.out_template, buf_map, inputs)

    # Cache miss: realize inputs, trace & capture all scheduled kernels
    for t in inputs:
      if t._buf is None:
        t.realize()
    input_id_to_slot: dict[int, int] = {}
    for slot, t in enumerate(inputs):
      aid = t._buf.alloc.id
      if aid not in input_id_to_slot:
        input_id_to_slot[aid] = slot

    prev_cap = schedule_mod._JIT_CAPTURE
    cap: list[schedule_mod.CapturedSchedule] = []
    schedule_mod._JIT_CAPTURE = cap
    try:
      raw_out = fn(*args, **kwargs)
      outs: list[Tensor] = []
      _extract_tensors(raw_out, outs)
      for o in outs:
        if o._buf is None:
          o.realize()
    finally:
      schedule_mod._JIT_CAPTURE = prev_cap

    # Build ReplayPlan if capture produced kernels
    if not cap:
      return raw_out

    produced_ids: set[int] = set()
    steps: list[_ReplayStep] = []
    for cs in cap:
      be = backend_for(cs.device)
      arena = be.alloc(cs.arena_size, np.uint8, cs.device) if cs.arena_size > 0 else None
      inter_views: list[tuple[int, object]] = []
      for aid, sz, st_dt, off in cs.intermediate_specs:
        assert arena is not None
        inter_views.append((aid, be.view(arena, st_dt, sz, off)))
      for aid, _, _ in cs.output_specs:
        produced_ids.add(aid)
      steps.append(_ReplayStep(cs.device, cs.compiled_kernels, arena, inter_views, cs.output_specs))

    input_bindings: list[tuple[int, int]] = []
    const_bufs: dict[int, object] = {}
    seen_inp_ids: set[int] = set()
    for cs in cap:
      for aid, buf in cs.input_bufs.items():
        if aid in produced_ids or aid in seen_inp_ids:
          continue
        seen_inp_ids.add(aid)
        if aid in input_id_to_slot:
          input_bindings.append((aid, input_id_to_slot[aid]))
        else:
          const_bufs[aid] = buf.data

    owners: dict[int, list] = {}
    if const_bufs:
      for o in gc.get_objects():
        if type(o) is Tensor and o._buf is not None and o._buf.alloc.id in const_bufs:
          owners.setdefault(o._buf.alloc.id, []).append(weakref.ref(o))
    out_tpl = _build_out_template(raw_out, input_id_to_slot, produced_ids)
    out_specs = {aid: (backend_for(s.device), sz, st_dt, s.device) for s in steps for aid, sz, st_dt in s.output_specs}
    cache[key] = _ReplayPlan(steps=steps, input_bindings=input_bindings, const_bufs=const_bufs, owners=owners,
                             out_template=out_tpl, out_specs=out_specs)
    return raw_out

  wrapped.clear_cache = cache.clear  # type: ignore[attr-defined]
  return wrapped
