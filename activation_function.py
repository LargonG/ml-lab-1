import numpy as np
from layer import Layer, Parameters
from abc import abstractmethod


class EmptyParameters(Parameters):
  EMPTY = np.empty(0, dtype=np.float32)

  def __init__(self, layer):
    super().__init__(layer)

  @property
  def size(self):
    return 0

  def get(self) -> np.ndarray:
    return self.EMPTY

  def set(self, params: np.ndarray) -> None:
    pass

  def gradient(self) -> np.ndarray:
    return self.EMPTY

  def fit(self, delta_x: np.ndarray) -> None:
    pass


class ActivationFunction(Layer):
  def __init__(self, size: int):
    super().__init__(size, size, EmptyParameters)

  def __switch_buffers(self):
    self._dx, self._pdx = self._pdx, self._dx
    self._y, self._py = self._py, self._y

  def _lazy_init(self, x: np.ndarray):
    self._x = x

    initialized = getattr(self, "_dx", None) is not None
    if initialized and self._dx.shape == self._x.shape:
      return

    memorized = getattr(self, "_pdx", None) is not None
    if memorized and self._pdx.shape == self._x.shape:
      self.__switch_buffers()
      return

    if initialized:
      self._pdx = self._dx
      self._py = self._y

    self._y = np.empty(self._x.shape, dtype=np.float32)
    self._dx = np.empty(self._x.shape, dtype=np.float32)

  @abstractmethod
  def activation_forward(self) -> np.ndarray:
    raise NotImplemented

  def forward(self, x: np.ndarray) -> np.ndarray:
    self._lazy_init(x)
    return self.activation_forward()

  def _free_memory(self):
    if hasattr(self, "_x"):
      del self._x
    if hasattr(self, "_y"):
      del self._y
    if hasattr(self, "_dx"):
      del self._dx

  @property
  def size(self):
    return self._input_size


class ReLU(ActivationFunction):
  def __init__(self, size: int, k: float):
    super().__init__(size)
    self._k = k

  def activation_forward(self) -> np.ndarray:
    np.maximum(self._k * self._x, self._x, out=self._y)
    return self._y

  def backward(self, dy: np.ndarray) -> np.ndarray:
    np.divide(self._y, self._x, out=self._dx)
    self._dx[np.isnan(self._dx)] = self._k
    np.multiply(self._dx, dy, out=self._dx)
    return self._dx


class Tanh(ActivationFunction):
  def __init__(self, size: int):
    super().__init__(size)

  def activation_forward(self) -> np.ndarray:
    np.tanh(self._x, out=self._y)
    return self._y

  def backward(self, dy: np.ndarray) -> np.ndarray:
    np.pow(self._y, 2, out=self._dx)
    np.subtract(1, self._dx, out=self._dx)
    np.multiply(self._dx, dy, out=self._dx)
    return self._dx


class Identity(ActivationFunction):
  def __init__(self, size: int):
    super().__init__(size)

  def activation_forward(self) -> np.ndarray:
    return self._x

  def backward(self, dy: np.ndarray) -> np.ndarray:
    return dy
