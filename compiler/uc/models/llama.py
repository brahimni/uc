"""Week 11: Llama / Qwen2 decoder with HF rotate_half RoPE, GQA, RMSNorm, SwiGLU, and fixed-size KV cache.

Matches tests/ref/llama_torch.py attribute naming 1-to-1.
All non-parameter runtime buffers (KV cache, RoPE cos/sin tables) are prefixed with `_`
so `get_state_dict` automatically excludes them.
"""
from __future__ import annotations
import math
import numpy as np
from uc import nn
from uc.dtype import dtypes
from uc.nn.state import load_state_dict
from uc.tensor import Tensor


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
  """HF rotate_half RoPE on (B, H, T, Hd) using slicing (compatible with UC_TORCH_SHIM)."""
  hd = x.shape[-1]
  half = hd // 2
  x1 = x[:, :, :, :half]
  x2 = x[:, :, :, half:]
  rot = Tensor.cat(-x2, x1, dim=-1)
  return x * cos + rot * sin


class _LlamaAttn:
  def __init__(self, cfg: dict):
    dim = cfg["dim"]
    self.n_heads = cfg["n_heads"]
    self.n_kv_heads = cfg["n_kv_heads"]
    self.hd = dim // self.n_heads
    self.max_seq_len = cfg["max_seq_len"]
    qkv_bias = bool(cfg.get("qkv_bias", False))
    self.q_proj = nn.Linear(dim, self.n_heads * self.hd, bias=qkv_bias)
    self.k_proj = nn.Linear(dim, self.n_kv_heads * self.hd, bias=qkv_bias)
    self.v_proj = nn.Linear(dim, self.n_kv_heads * self.hd, bias=qkv_bias)
    self.o_proj = nn.Linear(self.n_heads * self.hd, dim, bias=False)
    self._k_cache: Tensor | None = None
    self._v_cache: Tensor | None = None

  def reset_cache(self) -> None:
    self._k_cache = None
    self._v_cache = None

  def __call__(self, x: Tensor, cos: Tensor, sin: Tensor, start_pos: int) -> Tensor:
    B, T, D = x.shape
    H, KV, Hd = self.n_heads, self.n_kv_heads, self.hd
    end_pos = start_pos + T
    if end_pos > self.max_seq_len:
      raise ValueError(f"KV cache overflow: start_pos={start_pos} + T={T} > max_seq_len={self.max_seq_len}")

    q = self.q_proj(x).reshape(B, T, H, Hd).transpose(1, 2)
    k = self.k_proj(x).reshape(B, T, KV, Hd).transpose(1, 2)
    v = self.v_proj(x).reshape(B, T, KV, Hd).transpose(1, 2)

    q = _apply_rope(q, cos, sin)
    k = _apply_rope(k, cos, sin)

    dev = x.device
    if self._k_cache is None or self._k_cache.shape[0] != B or self._k_cache.dtype != x.dtype:
      self._k_cache = Tensor.zeros(B, KV, self.max_seq_len, Hd, dtype=x.dtype, device=dev)
      self._v_cache = Tensor.zeros(B, KV, self.max_seq_len, Hd, dtype=x.dtype, device=dev)

    # Update fixed-size KV cache slice [start_pos, end_pos) via masked assign
    pos = Tensor.arange(self.max_seq_len, dtype=dtypes.i32, device=dev).reshape(1, 1, self.max_seq_len, 1)
    mask = (pos >= start_pos).where(pos < end_pos, False)
    pad_t = ((0, 0), (0, 0), (start_pos, self.max_seq_len - end_pos), (0, 0))
    k_pad = k.pad(pad_t)
    v_pad = v.pad(pad_t)
    with Tensor.no_grad():
      self._k_cache.assign(mask.where(k_pad, self._k_cache))
      self._v_cache.assign(mask.where(v_pad, self._v_cache))

    k_cur = self._k_cache[:, :, :end_pos, :]
    v_cur = self._v_cache[:, :, :end_pos, :]

    if T == 1:
      a = q.scaled_dot_product_attention(k_cur, v_cur, is_causal=False)
    elif start_pos == 0:
      a = q.scaled_dot_product_attention(k_cur, v_cur, is_causal=True)
    else:
      # Chunked prefill (T > 1, start_pos > 0): explicit shifted causal mask
      if KV != H:
        rep = H // KV
        k_rep = k_cur.unsqueeze(2).expand(B, KV, rep, end_pos, Hd).reshape(B, H, end_pos, Hd)
        v_rep = v_cur.unsqueeze(2).expand(B, KV, rep, end_pos, Hd).reshape(B, H, end_pos, Hd)
      else:
        k_rep, v_rep = k_cur, v_cur
      scores = (q @ k_rep.transpose(-2, -1)) * (1.0 / math.sqrt(Hd))
      rows = Tensor.arange(T, dtype=dtypes.i32, device=dev).reshape(1, 1, T, 1).expand(B, H, T, end_pos)
      cols = Tensor.arange(end_pos, dtype=dtypes.i32, device=dev).reshape(1, 1, 1, end_pos).expand(B, H, T, end_pos)
      scores = (cols <= (rows + start_pos)).where(scores, float("-inf"))
      a = scores.softmax(axis=-1) @ v_rep

    return self.o_proj(a.transpose(1, 2).reshape(B, T, D))


class _LlamaMLP:
  def __init__(self, cfg: dict):
    dim = cfg["dim"]
    hid = cfg["hidden_dim"]
    self.gate_proj = nn.Linear(dim, hid, bias=False)
    self.up_proj = nn.Linear(dim, hid, bias=False)
    self.down_proj = nn.Linear(hid, dim, bias=False)

  def __call__(self, x: Tensor) -> Tensor:
    return self.down_proj(self.gate_proj(x).silu() * self.up_proj(x))


class _LlamaLayer:
  def __init__(self, cfg: dict):
    dim = cfg["dim"]
    eps = cfg.get("norm_eps", 1e-6)
    self.input_layernorm = nn.RMSNorm(dim, eps=eps)
    self.self_attn = _LlamaAttn(cfg)
    self.post_attention_layernorm = nn.RMSNorm(dim, eps=eps)
    self.mlp = _LlamaMLP(cfg)

  def __call__(self, x: Tensor, cos: Tensor, sin: Tensor, start_pos: int) -> Tensor:
    x = x + self.self_attn(self.input_layernorm(x), cos, sin, start_pos)
    x = x + self.mlp(self.post_attention_layernorm(x))
    return x


class _LlamaModel:
  def __init__(self, cfg: dict):
    self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["dim"])
    self.layers = [_LlamaLayer(cfg) for _ in range(cfg["n_layers"])]
    self.norm = nn.RMSNorm(cfg["dim"], eps=cfg.get("norm_eps", 1e-6))


class Llama:
  def __init__(self, config: dict):
    self.config = config
    self.model = _LlamaModel(config)
    self.lm_head = None if config.get("tie_embeddings", False) else nn.Linear(config["dim"], config["vocab_size"], bias=False)
    hd = config["dim"] // config["n_heads"]
    theta = float(config.get("rope_theta", 10000.0))
    max_seq = int(config["max_seq_len"])
    inv = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
    pos = np.arange(max_seq, dtype=np.float32)
    freqs = pos[:, None] * inv[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    self._cos_np = np.cos(emb).astype(np.float32)
    self._sin_np = np.sin(emb).astype(np.float32)
    self._cos: Tensor | None = None
    self._sin: Tensor | None = None

  def reset_cache(self) -> None:
    for layer in self.model.layers:
      layer.self_attn.reset_cache()

  def _get_rope_tables(self, device: str) -> tuple[Tensor, Tensor]:
    if self._cos is None or self._cos.device != device:
      self._cos = Tensor(self._cos_np, device=device)
      self._sin = Tensor(self._sin_np, device=device)
    return self._cos, self._sin

  def __call__(self, tokens: Tensor, start_pos: int = 0) -> Tensor:
    _, T = tokens.shape
    cos_all, sin_all = self._get_rope_tables(tokens.device)
    cos = cos_all[start_pos:start_pos + T].unsqueeze(0).unsqueeze(0)
    sin = sin_all[start_pos:start_pos + T].unsqueeze(0).unsqueeze(0)
    x = self.model.embed_tokens(tokens)
    for layer in self.model.layers:
      x = layer(x, cos, sin, start_pos)
    x = self.model.norm(x)
    if self.lm_head is None:
      return x @ self.model.embed_tokens.weight.T
    return self.lm_head(x)

  @classmethod
  def from_hf(cls, state_dict: dict[str, Tensor], config: dict) -> Llama:
    m = cls(config)
    load_state_dict(m, state_dict, strict=True)
    return m
