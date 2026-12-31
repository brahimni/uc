"""Week 6: ResNet-18 matching torchvision & tests/ref/resnet_torch.py naming."""
from __future__ import annotations
from uc import nn
from uc.tensor import Tensor


class _BasicBlock:
  def __init__(self, cin: int, cout: int, stride: int = 1):
    self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
    self.bn1 = nn.BatchNorm2d(cout)
    self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
    self.bn2 = nn.BatchNorm2d(cout)
    if stride != 1 or cin != cout:
      self.downsample = [nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout)]
    else:
      self.downsample = None

  def __call__(self, x: Tensor) -> Tensor:
    out = self.bn1(self.conv1(x)).relu()
    out = self.bn2(self.conv2(out))
    sc = x
    if self.downsample is not None:
      sc = self.downsample[1](self.downsample[0](x))
    return (out + sc).relu()


class ResNet18:
  def __init__(self, num_classes: int = 1000):
    self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
    self.bn1 = nn.BatchNorm2d(64)
    self.layer1 = [_BasicBlock(64, 64, 1), _BasicBlock(64, 64, 1)]
    self.layer2 = [_BasicBlock(64, 128, 2), _BasicBlock(128, 128, 1)]
    self.layer3 = [_BasicBlock(128, 256, 2), _BasicBlock(256, 256, 1)]
    self.layer4 = [_BasicBlock(256, 512, 2), _BasicBlock(512, 512, 1)]
    self.fc = nn.Linear(512, num_classes)

  def __call__(self, x: Tensor) -> Tensor:
    x = self.bn1(self.conv1(x)).relu()
    x = x.max_pool2d(3, stride=2, padding=1)
    for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
      for blk in layer:
        x = blk(x)
    x = x.mean(axis=(2, 3))
    return self.fc(x)
