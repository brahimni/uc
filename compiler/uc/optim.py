"""Week 6: Optimizers (`SGD`, `AdamW`) matching PyTorch semantics."""
from __future__ import annotations
import numpy as np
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


class FusedStep:
  """Gradient clipping plus AdamW for every parameter of `opts`, as one @jit function: one schedule, replayed.

  `AdamW.step` schedules one update per parameter on the host, and clipping by norm reads the norm back to the
  host first.  Here the step-dependent scalars (lr, the bias corrections) go in as a tensor argument, so every step
  traces the same graph; the clip coefficient min(1, max_norm / (norm + 1e-6)) stays on the device, like
  torch.nn.utils.clip_grad_norm_.  Returns the gradient norm (a lazy Tensor: read it only when you log it).

    step = FusedStep([AdamW(decay), AdamW(no_decay, weight_decay=0)], max_norm=1.0)
    norm = step(grads)          # grads in the order of opts' params; updates params, m and v
  """

  def __init__(self, opts: list[AdamW], max_norm: float | None = None):
    from uc.jit import jit
    self.opts = list(opts)
    self.max_norm = max_norm
    self.params = [p for o in self.opts for p in o.params]
    self._fn = jit(self._update)

  def _update(self, hp: Tensor, *grads: Tensor):
    with Tensor.no_grad():
      gs = list(grads)
      sq = None
      for g in gs:
        s = (g * g).sum()
        sq = s if sq is None else sq + s
      norm = sq.sqrt()
      if self.max_norm is not None:
        coef = (self.max_norm / (norm + 1e-6)).minimum(1.0)
        gs = [g * coef for g in gs]
      outs, k = [], 0
      for oi, o in enumerate(self.opts):
        lr, bc1, bc2 = (hp[3 * oi + j] for j in range(3))
        for i, p in enumerate(o.params):
          g = gs[k]
          k += 1
          m = o.b1 * o.m[i] + (1.0 - o.b1) * g
          v = o.b2 * o.v[i] + (1.0 - o.b2) * (g * g)
          p_upd = p * (1.0 - lr * o.weight_decay) - lr * (m / bc1) / ((v / bc2).sqrt() + o.eps)
          outs += [m, v, p_upd]
      res = realize_uops([norm._uop] + [t._uop for t in outs], device=norm.device)
      wrap = lambda t: Tensor._from_buf(res[t._uop], t.shape, t.device)
      return wrap(norm), [wrap(t) for t in outs]

  def __call__(self, grads: list[Tensor]) -> Tensor:
    if len(grads) != len(self.params):
      raise ValueError(f"FusedStep: {len(grads)} gradients for {len(self.params)} parameters")
    hp = []
    for o in self.opts:
      o.t += 1
      hp += [o.lr, 1.0 - o.b1 ** o.t, 1.0 - o.b2 ** o.t]
    dev = self.params[0].device
    norm, outs = self._fn(Tensor(np.array(hp, np.float32), device=dev), *grads)
    k = 0
    for o in self.opts:
      for i, p in enumerate(o.params):
        o.m[i].assign(outs[k]); o.v[i].assign(outs[k + 1]); p.assign(outs[k + 2])
        k += 3
    return norm
