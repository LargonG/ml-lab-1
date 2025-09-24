from __future__ import annotations
import module as nn
import numpy as np
import typing as tp


class LinearParameters(nn.Parameters):
  def __init__(self, module: Linear):
    super().__init__(module)
    self.__module = module

  def get(self) -> np.ndarray:
    w = self.__module._w.reshape(-1)
    b = self.__module._b.reshape(-1)
    return np.concatenate([w, b])

  def gradient(self):
    dw = self.__module._dw.reshape(-1)
    db = self.__module._db.reshape(-1)
    return np.concatenate([dw, db])

  def fit(self, delta: np.ndarray):
    sep = self.__module._w.size
    self.__module._w += delta[:sep].reshape(self.__module._w.shape)
    self.__module._b += delta[sep:].reshape(self.__module._b.shape)


class Linear(nn.Module):

  def __init__(self,
               input_size: int,
               output_size: int,
               initial_function: nn.InitialFunction,
               dtype: tp.Any = np.float64):  # type: ignore
    super().__init__(LinearParameters)

    self.__size = (input_size, output_size)

    self._w = initial_function(self.__size, dtype=dtype)
    self._b = np.zeros(output_size, dtype=dtype)

  def forward(self, x) -> np.ndarray:
    self.__x = x
    return self.__x @ self._w + self._b

  def backward(self, dy) -> np.ndarray:
    dx = dy @ self._w.T
    self._dw = self.__x.T @ dy
    self._db = dy.mean(0)

    return dx
