from __future__ import annotations
import numpy as np
import typing as tp
import module as nn


class SequentialParameters(nn.Parameters):
  def __init__(self, module: Sequential):
    super().__init__(module)
    self.__module = module

  def get(self):
    return np.concatenate([layer.parameters.get() for layer in self.__module._layers])

  def gradient(self):
    return np.concatenate([layer.parameters.gradient() for layer in self.__module._layers])

  def fit(self, delta: np.ndarray):
    cur = delta
    for layer in self.__module._layers:
      leng = layer.parameters.gradient().size
      layer.parameters.fit(cur[:leng])
      cur = cur[leng:]


class Sequential(nn.Module):
  def __init__(self,
               layers: list[nn.Module]):
    super().__init__(SequentialParameters)

    self._layers = layers

  def forward(self, x: np.ndarray) -> np.ndarray:
    for layer in self._layers:
      x = layer.forward(x)
    return x

  def backward(self, dy) -> np.ndarray:
    for layer in self._layers[::-1]:
      dy = layer.backward(dy)
    return dy
