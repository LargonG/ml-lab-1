from layer import Layer, Parameters
from typing import Callable
import numpy as np


class LinearParameters(Parameters):
  def __init__(self, layer):
    super().__init__(layer)

  @property
  def _splitter(self):
    return self._layer.input_size * self._layer.output_size

  @property
  def size(self):
    if hasattr(self, "_size"):
      return self._size
    self._size = self._layer._w.size + self._layer._b.size
    return self._size

  def get(self) -> np.ndarray:
    self._lazy_init(self.size)
    return np.concatenate([self._layer._w.reshape(-1), self._layer._b.reshape(-1)], out=self._buffer)
    # return np.vstack([self._layer._w, self._layer._b]).reshape(-1)

  def set(self, params: np.ndarray):
    w = params[:self._splitter].reshape(
        self._layer._w.shape)
    b = params[self._splitter:].reshape(
        self._layer._b.shape)

    self._layer._w[:] = w
    self._layer._b[:] = b

  def gradient(self) -> np.ndarray:
    self._lazy_init(self.size)
    return np.concatenate([self._layer.dw.reshape(-1), self._layer.db.reshape(-1)], out=self._buffer)
    # return np.vstack([self._layer.dw, self._layer.db]).reshape(-1)

  def fit(self, delta_x: np.ndarray):
    dw = delta_x[:self._splitter].reshape(
        self._layer.dw.shape
    )
    db = delta_x[self._splitter:].reshape(self._layer.db.shape)

    self._layer._w += dw
    self._layer._b += db


class Linear(Layer):
  def __init__(self,
               input_size: int,
               output_size: int,
               initial_function: Callable[[int, int], np.ndarray]):
    super().__init__(input_size, output_size, LinearParameters)

    self._w: np.ndarray = initial_function(input_size, output_size)
    self._b: np.ndarray = np.zeros(output_size)

  @property
  def dw(self):
    if hasattr(self, "_dw"):
      return self._dw
    self._dw = np.empty((self.input_size, self.output_size))
    return self._dw

  @property
  def db(self):
    if hasattr(self, "_db"):
      return self._db
    self._db = np.empty(self.output_size)
    return self._db

  def __switch_buffers(self):
    """
    Сменяем буфферы, считаем,
    что существует
    self._dx, self._y, self._pdx, self._py
    """
    buf_dx = self._dx
    buf_y = self._y
    self._dx = self._pdx
    self._y = self._py
    self._pdx = buf_dx
    self._py = buf_y

  def _lazy_init(self, x: np.ndarray):
    self._x = x

    if hasattr(self, "_dx") and self._x.shape == self._dx.shape:
      return

    if hasattr(self, "_pdx") and self._x.shape == self._pdx.shape:
      self.__switch_buffers()
      return

    if hasattr(self, "_dx"):
      self._pdx = self._dx
      self._py = self._y

    batch_size: int = self._x.shape[0]

    self._y: np.ndarray = np.empty((batch_size, self.output_size))
    self._dx: np.ndarray = np.empty((batch_size, self.input_size))

  def forward(self, x: np.ndarray) -> np.ndarray:
    self._lazy_init(x)

    # <=> self._y = self._x @ self._w + self._b
    np.dot(self._x, self._w, out=self._y)
    self._y += self._b

    return self._y

  def backward(self, dy: np.ndarray) -> np.ndarray:
    # <=> self._dx = dy @ self._w.T
    np.dot(dy, self._w.T, out=self._dx)

    # <=> self._dw = self._x.T @ dy
    np.dot(self._x.T, dy, out=self.dw)

    # <=> self._db = dy.sum(0)
    np.sum(dy, axis=0, out=self.db)

    return self._dx

  def _free_memory(self):
    if hasattr(self, "_y"):
      del self._y
    if hasattr(self, "_dx"):
      del self._dx
    if hasattr(self, "_x"):
      del self._x

    if hasattr(self, "_dw"):
      del self._dw
    if hasattr(self, "_db"):
      del self._db


def __test_linear():
  linear = Linear(100, 2, lambda x, y: np.random.rand(x, y))
  print(linear(np.ones((1, 100))))

  linear2 = Linear(100, 3, lambda x, y: np.ones((x, y)))
  print(linear2(np.ones((2, 100))))


if __name__ == "__main__":
  __test_linear()
