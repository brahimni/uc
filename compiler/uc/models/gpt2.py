"""Week 6: GPT-2 matching HF openai-community/gpt2 & tests/ref/gpt2_torch.py naming."""
from __future__ import annotations
from uc import nn
from uc.nn.state import load_state_dict
from uc.tensor import Tensor


class _HFLinear:
  """HF GPT-2 Conv1D-style linear with weight stored as (in_features, out_features)."""
  def __init__(self, in_f: int, out_f: int):
    self.weight = Tensor.zeros(in_f, out_f, requires_grad=True)
    self.bias = Tensor.zeros(out_f, requires_grad=True)

  def __call__(self, x: Tensor) -> Tensor:
    return x @ self.weight + self.bias


class _Attn:
  def __init__(self, cfg: dict):
    c = cfg["n_embd"]
    self.n_head = cfg["n_head"]
    self.c_attn = _HFLinear(c, 3 * c)
    self.c_proj = _HFLinear(c, c)

  def __call__(self, x: Tensor) -> Tensor:
    B, T, C = x.shape
    H = self.n_head
    qkv = self.c_attn(x)
    q = qkv[:, :, :C].reshape(B, T, H, C // H).transpose(1, 2)
    k = qkv[:, :, C:2 * C].reshape(B, T, H, C // H).transpose(1, 2)
    v = qkv[:, :, 2 * C:3 * C].reshape(B, T, H, C // H).transpose(1, 2)
    a = q.scaled_dot_product_attention(k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
    return self.c_proj(a)


class _MLP:
  def __init__(self, cfg: dict):
    c = cfg["n_embd"]
    self.c_fc = _HFLinear(c, 4 * c)
    self.c_proj = _HFLinear(4 * c, c)

  def __call__(self, x: Tensor) -> Tensor:
    return self.c_proj(self.c_fc(x).gelu())


class _Block:
  def __init__(self, cfg: dict):
    c = cfg["n_embd"]
    eps = cfg.get("layer_norm_eps", 1e-5)
    self.ln_1 = nn.LayerNorm(c, eps=eps)
    self.attn = _Attn(cfg)
    self.ln_2 = nn.LayerNorm(c, eps=eps)
    self.mlp = _MLP(cfg)

  def __call__(self, x: Tensor) -> Tensor:
    x = x + self.attn(self.ln_1(x))
    x = x + self.mlp(self.ln_2(x))
    return x


class GPT2:
  def __init__(self, config: dict):
    self.config = config
    c = config["n_embd"]
    eps = config.get("layer_norm_eps", 1e-5)
    self.wte = nn.Embedding(config["vocab_size"], c)
    self.wpe = nn.Embedding(config["n_ctx"], c)
    self.h = [_Block(config) for _ in range(config["n_layer"])]
    self.ln_f = nn.LayerNorm(c, eps=eps)

  def __call__(self, tokens: Tensor) -> Tensor:
    _, T = tokens.shape
    x = self.wte(tokens) + self.wpe.weight[:T]
    for blk in self.h:
      x = blk(x)
    x = self.ln_f(x)
    return x @ self.wte.weight.T

  @classmethod
  def from_hf(cls, state_dict: dict[str, Tensor], config: dict) -> GPT2:
    m = cls(config)
    cleaned = {k.removeprefix("transformer."): v for k, v in state_dict.items()}
    # Drop optional lm_head / attn.bias buffers if present in HF checkpoints
    filtered = {k: v for k, v in cleaned.items() if k != "lm_head.weight" and not k.endswith(".attn.bias") and not k.endswith(".attn.masked_bias")}
    load_state_dict(m, filtered, strict=True)
    return m
