"""Week 6: MNIST MLP and CNN models."""
from __future__ import annotations
from uc import nn
from uc.tensor import Tensor


class MLP:
  def __init__(self):
    self.fc1 = nn.Linear(784, 256)
    self.fc2 = nn.Linear(256, 128)
    self.fc3 = nn.Linear(128, 10)

  def __call__(self, x: Tensor) -> Tensor:
    h = x.flatten(1)
    h = self.fc1(h).relu()
    h = self.fc2(h).relu()
    return self.fc3(h)


class CNN:
  def __init__(self):
    self.c1 = nn.Conv2d(1, 16, 3, padding=1)
    self.c2 = nn.Conv2d(16, 32, 3, padding=1)
    self.fc = nn.Linear(32 * 7 * 7, 10)

  def __call__(self, x: Tensor) -> Tensor:
    h = self.c1(x).relu().max_pool2d(2)
    h = self.c2(h).relu().max_pool2d(2)
    return self.fc(h.flatten(1))
