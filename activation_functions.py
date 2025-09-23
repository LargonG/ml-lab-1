import numpy as np
import typing as tp
import module as nn


class EmptyParameters(nn.Parameters):
  def __init__(self, module):
    super().__init__(module)

  def get(self):
    return np.empty(0)

  def gradient(self):
    return np.empty(0)


class ReLU(nn.Module):
  def __init__(self):
    super().__init__(EmptyParameters)

  def forward(self, x) -> np.ndarray:
    self.__y = np.maximum(0, x)
    return self.__y

  def backward(self, dy) -> np.ndarray:
    return np.minimum(1, self.__y) * dy


class Tanh(nn.Module):
  def __init__(self):
    super().__init__(EmptyParameters)

  def forward(self, x) -> np.ndarray:
    self.__y = np.tanh(x)
    return self.__y

  def backward(self, dy) -> np.ndarray:
    return (1 - self.__y ** 2) * dy


class Id(nn.Module):
  def __init__(self):
    super().__init__(EmptyParameters)

  def forward(self, x):
    return x

  def backward(self, dy):
    return dy
