from __future__ import annotations
import numpy as np
import typing as tp
import module as nn


class RBFParamerters(nn.Parameters):
  def __init__(self, module: RBF):
    super().__init__(module)
    self._module = module

  def get(self) -> np.ndarray:
    v = self._module._v.reshape(-1)
    return v

  def gradient(self) -> np.ndarray:
    dv = self._module._dv.reshape(-1)
    return dv

  def fit(self, delta: np.ndarray):
    dv = delta.reshape(self._module._v.shape)
    self._module._v += dv


class RBF(nn.Module):
  def __init__(self,
               input_size: int,
               output_size: int,
               sigma: float,
               initial_fucnction: nn.InitialFunction,
               dtype: tp.Any = np.float64):
    super().__init__(RBFParamerters)
    self.__size = (input_size, output_size)

    self._v = initial_fucnction(self.__size, dtype)
    self._sigma2 = sigma ** 2
    self._gamma = -1 / (2 * self._sigma2)

  def forward(self, x: np.ndarray) -> np.ndarray:
    self.__x = x

    x2 = (self.__x ** 2).sum(axis=1, keepdims=True)  # [Batch, 1]
    v2 = (self._v ** 2).sum(axis=0)  # [Output]

    dist = x2 + v2 - 2 * (self.__x @ self._v)

    self._y: np.ndarray = np.exp(self._gamma * dist)

    return self._y

  def backward(self, dy: np.ndarray) -> np.ndarray:
    dyy = dy * self._y

    dist = ((self._v.T[None, :, :] - self.__x[:, None, :]))

    dx = np.einsum("nk,nkm->nm", dyy, dist) / self._sigma2
    self._dv = -1 * np.einsum("nk,nkm->mk", dyy, dist) / self._sigma2

    return dx
