"""Week 6: Optimizers (`SGD`, `AdamW`) matching PyTorch semantics."""
from __future__ import annotations
from uc.schedule import realize_uops
from uc.tensor import Tensor


class _Optimizer:
  def __init__(self, params: list[Tensor], lr: float):
    self.params = list(params)
    self.lr = float(lr)

  def zero_grad(self) -> None:
    for p in self.params:
      p.grad = None


class SGD(_Optimizer):
  def __init__(self, params: list[Tensor], lr: float, momentum: float = 0.0, weight_decay: float = 0.0):
    super().__init__(params, lr)
    self.momentum = float(momentum)
    self.weight_decay = float(weight_decay)
    self.v: list[Tensor | None] = [None] * len(self.params)

  def step(self) -> None:
    with Tensor.no_grad():
      new_p: list[tuple[int, Tensor]] = []
      new_v: list[tuple[int, Tensor]] = []
      for i, p in enumerate(self.params):
        if p.grad is None:
          continue
        g = p.grad
        if self.weight_decay != 0.0:
          g = g + self.weight_decay * p
        if self.momentum != 0.0:
          if self.v[i] is None:
            v = g
          else:
            v = self.momentum * self.v[i] + g
          new_v.append((i, v))
          g = v
        new_p.append((i, p - self.lr * g))
      for i, v in new_v:
        v.realize()
        self.v[i] = v
      for i, np_t in new_p:
        self.params[i].assign(np_t)


class AdamW(_Optimizer):
  def __init__(self, params: list[Tensor], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
               eps: float = 1e-8, weight_decay: float = 0.01):
    super().__init__(params, lr)
    self.b1 = float(betas[0])
    self.b2 = float(betas[1])
    self.eps = float(eps)
    self.weight_decay = float(weight_decay)
    self.t = 0
    self.m: list[Tensor] = [
      Tensor.zeros(*p.shape, dtype=p.dtype, device=p.device[0] if isinstance(p.device, tuple) else p.device).shard(p._placement.devices, p._placement.shard_axis)
      if p._placement is not None else Tensor.zeros(*p.shape, dtype=p.dtype, device=p.device)
      for p in self.params
    ]
    self.v: list[Tensor] = [
      Tensor.zeros(*p.shape, dtype=p.dtype, device=p.device[0] if isinstance(p.device, tuple) else p.device).shard(p._placement.devices, p._placement.shard_axis)
      if p._placement is not None else Tensor.zeros(*p.shape, dtype=p.dtype, device=p.device)
      for p in self.params
    ]

  def step(self) -> None:
    self.t += 1
    bc1 = 1.0 - self.b1 ** self.t
    bc2 = 1.0 - self.b2 ** self.t
    lr = self.lr
    wd = self.weight_decay
    with Tensor.no_grad():
      for i, p in enumerate(self.params):
        if p.grad is None:
          continue
        g = p.grad
        m = self.b1 * self.m[i] + (1.0 - self.b1) * g
        v = self.b2 * self.v[i] + (1.0 - self.b2) * (g * g)
        m_hat = m / bc1
        v_hat = v / bc2
        p_upd = p * (1.0 - lr * wd) - lr * m_hat / (v_hat.sqrt() + self.eps)
        if p._placement is not None:
          m.realize()
          v.realize()
          p_upd.realize()
          self.m[i].assign(m)
          self.v[i].assign(v)
          p.assign(p_upd)
        else:
          # Batch-realize (m, v, p_upd) together so g and intermediate stats fuse cleanly!
          res = realize_uops([m._uop, v._uop, p_upd._uop], device=p.device)
          self.m[i].assign(Tensor._from_buf(res[m._uop], p.shape, p.device))
          self.v[i].assign(Tensor._from_buf(res[v._uop], p.shape, p.device))
          p.assign(Tensor._from_buf(res[p_upd._uop], p.shape, p.device))
