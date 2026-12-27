"""Week 6: Neural network layers (`uc.nn`)."""
from __future__ import annotations
import math
from uc.nn import state  # noqa: F401
from uc.tensor import Tensor


class Linear:
  def __init__(self, in_features: int, out_features: int, bias: bool = True):
    bound = 1.0 / math.sqrt(in_features)
    self.weight = Tensor.uniform(out_features, in_features, low=-bound, high=bound, requires_grad=True)
    self.bias = Tensor.uniform(out_features, low=-bound, high=bound, requires_grad=True) if bias else None

  def __call__(self, x: Tensor) -> Tensor:
    return x.linear(self.weight, self.bias)


class Embedding:
  def __init__(self, vocab_size: int, dim: int):
    self.weight = Tensor.randn(vocab_size, dim, requires_grad=True) * 0.02
    # Keep leaf requires_grad=True after scaling
    self.weight = Tensor(self.weight.numpy(), requires_grad=True)

  def __call__(self, idx: Tensor) -> Tensor:
    return self.weight[idx]


class Conv2d:
  def __init__(self, in_channels: int, out_channels: int, kernel_size: int | tuple[int, int],
               stride: int | tuple[int, int] = 1, padding: int | tuple[int, int] = 0, bias: bool = True):
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    self.stride = stride
    self.padding = padding
    bound = 1.0 / math.sqrt(in_channels * kh * kw)
    self.weight = Tensor.uniform(out_channels, in_channels, kh, kw, low=-bound, high=bound, requires_grad=True)
    self.bias = Tensor.uniform(out_channels, low=-bound, high=bound, requires_grad=True) if bias else None

  def __call__(self, x: Tensor) -> Tensor:
    return x.conv2d(self.weight, self.bias, stride=self.stride, padding=self.padding)


class LayerNorm:
  def __init__(self, dim: int, eps: float = 1e-5):
    self.eps = eps
    self.weight = Tensor.ones(dim, requires_grad=True)
    self.bias = Tensor.zeros(dim, requires_grad=True)

  def __call__(self, x: Tensor) -> Tensor:
    return x.layernorm(axis=-1, eps=self.eps) * self.weight + self.bias


class RMSNorm:
  def __init__(self, dim: int, eps: float = 1e-6):
    self.eps = eps
    self.weight = Tensor.ones(dim, requires_grad=True)

  def __call__(self, x: Tensor) -> Tensor:
    return x.rmsnorm(axis=-1, eps=self.eps) * self.weight


class BatchNorm2d:
  def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
    self.eps = eps
    self.momentum = momentum
    self.weight = Tensor.ones(num_features, requires_grad=True)
    self.bias = Tensor.zeros(num_features, requires_grad=True)
    self.running_mean = Tensor.zeros(num_features, requires_grad=False)
    self.running_var = Tensor.ones(num_features, requires_grad=False)

  def __call__(self, x: Tensor) -> Tensor:
    if Tensor.training:
      m = x.mean(axis=(0, 2, 3))
      v = x.var(axis=(0, 2, 3))
      with Tensor.no_grad():
        self.running_mean.assign((1.0 - self.momentum) * self.running_mean + self.momentum * m)
        self.running_var.assign((1.0 - self.momentum) * self.running_var + self.momentum * v)
    else:
      m = self.running_mean
      v = self.running_var
    c = x.shape[1]
    ms = m.reshape(1, c, 1, 1)
    vs = v.reshape(1, c, 1, 1)
    ws = self.weight.reshape(1, c, 1, 1)
    bs = self.bias.reshape(1, c, 1, 1)
    return (x - ms) * (vs + self.eps).rsqrt() * ws + bs
