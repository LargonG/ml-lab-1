from abc import ABC, abstractmethod
import numpy as np

from initial_function import InitialFunction
from layer import Layer
from linear import DumbLinear, Linear
from rbf import RBF


class Generator(ABC):
  def __init__(self) -> None:
    pass

  @abstractmethod
  def generate(self, input_size: int, output_size: int) -> Layer:
    raise NotImplemented

  def __call__(self, input_size: int, output_size: int) -> Layer:
    return self.generate(input_size, output_size)


class LinearGenerator(Generator):
  def __init__(self,
               init_func: InitialFunction) -> None:
    super().__init__()
    self._init_func = init_func

  def generate(self, input_size: int, output_size: int) -> Layer:
    return Linear(input_size, output_size, self._init_func)


class DumbLinearGenerator(Generator):
  def __init__(self,
               init_func: InitialFunction) -> None:
    super().__init__()
    self._init_func = init_func

  def generate(self, input_size: int, output_size: int) -> Layer:
    return DumbLinear(input_size, output_size, self._init_func)


class RBFGenerator(Generator):
  def __init__(self,
               init_func: InitialFunction,
               sigma: float) -> None:
    super().__init__()
    self._init_func = init_func
    self._sigma = sigma

  def generate(self, input_size: int, output_size: int) -> Layer:
    return RBF(input_size, output_size, self._init_func, self._sigma)


class MixedGenerator(Generator):
  def __init__(self,
               linear: LinearGenerator,
               rbf: RBFGenerator) -> None:
    super().__init__()
    self._linear = linear
    self._rbf = rbf
    self._toggle = True

  def generate(self, input_size: int, output_size: int) -> Layer:
    flag = self._toggle
    self._toggle = not self._toggle
    if flag:
      return self._linear(input_size, output_size)
    else:
      return self._rbf(input_size, output_size)
