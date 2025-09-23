from abc import abstractmethod
import numpy as np
import typing as tp
import module as nn


class Optimizer:
  def __init__(self):
    pass

  @abstractmethod
  def step(self):
    pass


class Adam(Optimizer):
  def __init__(self, params: nn.Parameters, dtype: tp.Any = np.float64,
               lr: float = 1e-9,
               betas: tuple[float, float] = (0.9, 0.99),
               eps: float = 1e-8
               ):
    self.__params = params

    dim = self.__params.get().size

    self.__v = np.zeros(dim, dtype=dtype)
    self.__G = np.zeros(dim, dtype=dtype)

    self.__lr = lr
    self.__b1 = betas[0]
    self.__b2 = betas[1]
    self.__eps = eps

  def step(self):
    g = self.__params.gradient()

    self.__v = self.__b1 * self.__v + (1 - self.__b1) * g
    self.__G = self.__b2 * self.__G + (1 - self.__b2) * (g ** 2)

    delta = (self.__lr * self.__v) / np.sqrt(self.__G + self.__eps)

    self.__params.fit(-delta)


class RMSProp(Optimizer):
  def __init__(self, params: nn.Parameters, dtype: tp.Any = np.float64,
               lr: float = 1e-3,
               gamma: float = 0.01,
               eps: float = 1e-4):
    self.__params = params

    dim = params.get().size
    self.__G = np.zeros(dim, dtype=dtype)

    self.__lr = lr
    self.__gamma = gamma
    self.__eps = eps

  def step(self):
    g = self.__params.gradient()

    self.__G = self.__G * self.__gamma + (1 - self.__gamma) * (g ** 2)

    delta = -self.__lr * g / (np.sqrt(self.__G) + self.__eps)

    self.__params.fit(delta)
