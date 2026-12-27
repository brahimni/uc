"""Week 6: safetensors mmap I/O and state_dict / parameter traversal."""
from __future__ import annotations
import json
import mmap
import struct
import numpy as np
from uc.dtype import dtypes
from uc.tensor import Tensor

_ST_TO_UC = {
  "F32": dtypes.f32,
  "F16": dtypes.f16,
  "BF16": dtypes.bf16,
  "I32": dtypes.i32,
  "I64": dtypes.i64,
  "U8": dtypes.u8,
  "I8": dtypes.i8,
  "U16": dtypes.u16,
  "U32": dtypes.u32,
  "BOOL": dtypes.bool,
}
_UC_TO_ST = {v: k for k, v in _ST_TO_UC.items()}


def safe_load(path: str, device: str | None = None) -> dict[str, Tensor]:
  """Load a safetensors file using mmap (supports bf16, f16, f32, i32, i64, u8, ...)."""
  out: dict[str, Tensor] = {}
  with open(path, "rb") as f:
    with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
      header_len = struct.unpack_from("<Q", mm, 0)[0]
      header = json.loads(mm[8:8 + header_len].decode("utf-8"))
      data_start = 8 + header_len
      for name, meta in header.items():
        if name == "__metadata__":
          continue
        dt_name = meta["dtype"]
        if dt_name not in _ST_TO_UC:
          raise ValueError(f"unsupported safetensors dtype {dt_name!r} for {name!r}")
        dt = _ST_TO_UC[dt_name]
        shape = tuple(meta["shape"])
        s, e = meta["data_offsets"]
        raw = mm[data_start + s:data_start + e]
        np_dt = np.uint16 if dt == dtypes.bf16 else dt.np
        arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(shape)
        out[name] = Tensor(arr, dtype=dt, device=device, requires_grad=False)
  return out


def safe_save(tensors: dict[str, Tensor], path: str) -> None:
  """Save a dict of named Tensors in safetensors format."""
  header: dict = {}
  blobs: list[bytes] = []
  off = 0
  for name, t in tensors.items():
    t.realize()
    assert t._buf is not None
    raw_arr = t._buf.data[:t.numel()] if t.numel() > 0 else t._buf.data[:0]
    b = np.ascontiguousarray(raw_arr).tobytes()
    header[name] = {
      "dtype": _UC_TO_ST[t.dtype],
      "shape": list(t.shape),
      "data_offsets": [off, off + len(b)],
    }
    blobs.append(b)
    off += len(b)
  h = json.dumps(header).encode("utf-8")
  pad = (-len(h)) % 8
  h += b" " * pad
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(h)))
    f.write(h)
    for b in blobs:
      f.write(b)


def _walk_obj(obj, prefix: str, out: dict[str, Tensor], seen: set[int]) -> None:
  oid = id(obj)
  if oid in seen:
    return
  if isinstance(obj, Tensor):
    if prefix:
      out[prefix] = obj
    return
  seen.add(oid)
  if isinstance(obj, dict):
    for k, v in obj.items():
      name = f"{prefix}.{k}" if prefix else str(k)
      _walk_obj(v, name, out, seen)
  elif isinstance(obj, (list, tuple)):
    for i, v in enumerate(obj):
      name = f"{prefix}.{i}" if prefix else str(i)
      _walk_obj(v, name, out, seen)
  elif hasattr(obj, "__dict__"):
    for k, v in vars(obj).items():
      if k.startswith("_"):
        continue
      name = f"{prefix}.{k}" if prefix else k
      _walk_obj(v, name, out, seen)


def get_state_dict(obj) -> dict[str, Tensor]:
  """Return dotted-name dict of all Tensors reachable from obj (including non-grad buffers)."""
  out: dict[str, Tensor] = {}
  _walk_obj(obj, "", out, set())
  return out


def get_parameters(obj) -> list[Tensor]:
  """Return unique Tensors with requires_grad=True reachable from obj."""
  sd = get_state_dict(obj)
  seen_ids: set[int] = set()
  params: list[Tensor] = []
  for t in sd.values():
    if t.requires_grad and id(t) not in seen_ids:
      seen_ids.add(id(t))
      params.append(t)
  return params


def load_state_dict(obj, state_dict: dict[str, Tensor], strict: bool = True) -> None:
  """Assign tensors from state_dict into obj by dotted name, preserving requires_grad."""
  cur = get_state_dict(obj)
  if strict:
    missing = set(cur) - set(state_dict)
    unexpected = set(state_dict) - set(cur)
    if missing or unexpected:
      raise KeyError(f"state_dict mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
  for k, t in cur.items():
    if k in state_dict:
      src = state_dict[k]
      t.assign(src.cast(t.dtype) if src.dtype != t.dtype else src)
