from __future__ import annotations
from abc import abstractmethod
import numpy as np
import typing as tp


class Parameters:
  def __init__(self, module: Module):
    self._module = module

  @abstractmethod
  def get(self) -> np.ndarray:
    pass

  @abstractmethod
  def gradient(self) -> np.ndarray:
    pass

  @abstractmethod
  def fit(self, delta: np.ndarray):
    pass


class Module:
  def __init__(self, kParams: type[Parameters]):
    self.__params = kParams(self)

  @abstractmethod
  def forward(self, x) -> np.ndarray:
    pass

  @abstractmethod
  def backward(self, dy) -> np.ndarray:
    pass

  def __call__(self, x) -> np.ndarray:
    return self.forward(x)

  @property
  def parameters(self):
    return self.__params


class InitialFunction:
  def __init__(self):
    self._generator = np.random.default_rng()

  @abstractmethod
  def generate(self, shape: tuple[int, ...], dtype: tp.Any = np.float64) -> np.ndarray:
    pass

  def __call__(self, shape: tuple[int, ...], dtype: tp.Any = np.float64):
    return self.generate(shape, dtype=dtype)


class Xavier(InitialFunction):
  def __init__(self):
    super().__init__()

  def generate(self, shape: tuple[int, ...], dtype: tp.Any = np.float64):
    x = np.sqrt(6 / sum(shape))
    return self._generator.uniform(-x, x, shape).astype(dtype)


class He(InitialFunction):
  def __init__(self,
               get_first_layer_size: bool = True):
    super().__init__()
    self.__first = get_first_layer_size

  def generate(self, shape: tuple[int, ...], dtype: tp.Any = np.float64):
    x = 2 / shape[0 if self.__first else 1]
    return self._generator.normal(0, x, size=shape).astype(dtype)


class Rand(InitialFunction):
  def __init__(self):
    super().__init__()

  def generate(self, shape: tuple[int, ...], dtype: tp.Any = np.float64):
    sigma = 1 / shape[0]
    return self._generator.normal(0, sigma, size=shape).astype(dtype)
