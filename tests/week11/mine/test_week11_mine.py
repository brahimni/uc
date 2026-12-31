"""Week 11 mine/: extra tests for `@jit` capture/replay and Llama KV cache."""
import numpy as np
import pytest
from uc import Tensor, stats
from uc.nn.state import get_state_dict
from helpers import DEVICE, close, models, skip_if_shim
from ref import configs

torch = pytest.importorskip("torch")
from ref import llama_torch  # noqa: E402


@skip_if_shim
def test_jit_multi_arg_kwargs_tuple_and_no_alias():
  from uc.jit import jit

  @jit
  def fn(a, b, scale=1.0):
    c = (a + b) * scale
    return c, c.sum(axis=-1)

  rng = np.random.default_rng(0)
  saved = []
  refs = []
  for i in range(4):
    a_np = rng.standard_normal((3, 5)).astype(np.float32)
    b_np = rng.standard_normal((3, 5)).astype(np.float32)
    if i == 2:
      stats.reset()
    c, s = fn(Tensor(a_np, device=DEVICE), Tensor(b_np, device=DEVICE), scale=2.5)
    saved.append((c, s))
    cr = (a_np + b_np) * 2.5
    refs.append((cr, cr.sum(axis=-1)))

  assert stats.compiles == 0
  # Verify earlier returned Tensors were NOT overwritten by later replays!
  for (c, s), (cr, sr) in zip(saved, refs):
    close(c, cr, atol=1e-5)
    close(s, sr, atol=1e-5)


@skip_if_shim
def test_jit_recaptures_on_shape_change():
  from uc.jit import jit

  @jit
  def f(x):
    return (x * x + 1.0).relu()

  rng = np.random.default_rng(1)
  x1 = rng.standard_normal((4, 6)).astype(np.float32)
  x2 = rng.standard_normal((7, 3)).astype(np.float32)
  close(f(Tensor(x1, device=DEVICE)), np.maximum(x1 * x1 + 1.0, 0.0))
  close(f(Tensor(x2, device=DEVICE)), np.maximum(x2 * x2 + 1.0, 0.0))
  stats.reset()
  x1b = rng.standard_normal((4, 6)).astype(np.float32)
  close(f(Tensor(x1b, device=DEVICE)), np.maximum(x1b * x1b + 1.0, 0.0))
  assert stats.compiles == 0


@skip_if_shim
def test_jit_handles_internal_realize():
  from uc.jit import jit

  w = Tensor(np.eye(4, dtype=np.float32) * 2.0, device=DEVICE).realize()

  @jit
  def f(x):
    h = (x @ w).realize()
    return (h + 1.0).sum(axis=-1)

  rng = np.random.default_rng(2)
  for i in range(4):
    if i == 2:
      stats.reset()
    x = rng.standard_normal((3, 4)).astype(np.float32)
    close(f(Tensor(x, device=DEVICE)), (x * 2.0 + 1.0).sum(axis=-1), atol=1e-5)
  assert stats.compiles == 0


@models
def test_llama_chunked_prefill_and_reset_cache():
  from uc.models.llama import Llama

  cfg = configs.LLAMA_TINY
  sd = llama_torch.init(cfg, seed=5)
  m = Llama.from_hf({k: Tensor(v.detach().numpy(), device=DEVICE) for k, v in sd.items()}, cfg)

  # KV cache and RoPE tables must NOT pollute state_dict
  msd = get_state_dict(m)
  assert set(msd.keys()) == set(sd.keys())

  rng = np.random.default_rng(5)
  tok1 = rng.integers(0, cfg["vocab_size"], (1, 10)).astype(np.int32)
  ref1 = llama_torch.forward(sd, torch.tensor(tok1).long(), cfg).detach().numpy()
  close(m(Tensor(tok1[:, :4], device=DEVICE), start_pos=0), ref1[:, :4], atol=2e-4, rtol=1e-3)
  close(m(Tensor(tok1[:, 4:7], device=DEVICE), start_pos=4), ref1[:, 4:7], atol=2e-4, rtol=1e-3)
  close(m(Tensor(tok1[:, 7:10], device=DEVICE), start_pos=7), ref1[:, 7:10], atol=2e-4, rtol=1e-3)

  # Reset cache and run a completely different prompt
  m.reset_cache()
  tok2 = rng.integers(0, cfg["vocab_size"], (1, 6)).astype(np.int32)
  ref2 = llama_torch.forward(sd, torch.tensor(tok2).long(), cfg).detach().numpy()
  close(m(Tensor(tok2, device=DEVICE), start_pos=0), ref2, atol=2e-4, rtol=1e-3)
