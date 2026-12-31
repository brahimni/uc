"""optim.FusedStep: clip + AdamW as one replayed @jit function, against torch's clip_grad_norm_ + AdamW."""
import numpy as np
import pytest
from uc import Tensor, optim, stats

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("max_norm", [None, 0.5, 100.0])
def test_fused_step_matches_torch(max_norm):
  rng = np.random.default_rng(1)
  shapes = [(8, 4), (4,), (3, 5, 2)]
  init = [rng.standard_normal(s).astype(np.float32) for s in shapes]
  ps = [Tensor(a.copy(), requires_grad=True) for a in init]
  step = optim.FusedStep([optim.AdamW(ps[:2], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1),
                          optim.AdamW(ps[2:], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0)], max_norm=max_norm)
  tps = [torch.tensor(a.copy(), requires_grad=True) for a in init]
  topt = torch.optim.AdamW([{"params": tps[:2], "weight_decay": 0.1}, {"params": tps[2:], "weight_decay": 0.0}], lr=1e-2, betas=(0.9, 0.95))
  for it in range(5):
    lr = 1e-2 * (it + 1) / 5
    for o in step.opts: o.lr = lr
    for gr in topt.param_groups: gr["lr"] = lr
    gs = [rng.standard_normal(s).astype(np.float32) * 3 for s in shapes]
    stats.reset()
    norm = step([Tensor(g) for g in gs])
    if it >= 2:
      assert stats.compiles == 0, "replays should not compile"
    for t, g in zip(tps, gs): t.grad = torch.tensor(g)
    tn = torch.nn.utils.clip_grad_norm_(tps, max_norm) if max_norm else torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(t.grad) for t in tps]))
    topt.step()
    np.testing.assert_allclose(norm.item(), float(tn), rtol=1e-5)
    for p, t in zip(ps, tps):
      np.testing.assert_allclose(p.numpy(), t.detach().numpy(), rtol=1e-5, atol=1e-6)
