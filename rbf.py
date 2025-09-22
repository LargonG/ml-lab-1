import numpy as np
from layer import Layer, Parameters
from typing import Callable


class RBFParameters(Parameters):
  def __init__(self, layer):
    super().__init__(layer)

  @property
  def size(self):
    return self._layer._v.size

  def get(self):
    # self._layer._v : np.ndarray
    return self._layer._v.reshape(-1)

  def set(self, params: np.ndarray) -> None:
    self._layer._v[:] = params.reshape(self._layer._v.shape)

  def gradient(self) -> np.ndarray:
    return self._layer.dv.reshape(-1)

  def fit(self, delta_x: np.ndarray) -> None:
    dv = delta_x.reshape(self._layer._dv.shape)
    self._layer._v += dv


class RBF(Layer):
  __dists: dict[tuple[int, int, int], np.ndarray] = dict()

  def __init__(self,
               input_size: int,
               output_size: int,
               initial_function: Callable[[int, int], np.ndarray],
               sigma: float = 4):
    super().__init__(input_size, output_size, RBFParameters)

    self._v: np.ndarray = initial_function(input_size, output_size)

    self._sigma2 = sigma ** 2
    self._gamma = - 1 / (2 * self._sigma2)

  @property
  def dv(self):
    dv = getattr(self, "_dv", None) is not None
    if not dv:
      self._dv = np.empty((self.input_size, self.output_size))
    return self._dv

  def __switch_buffers(self):
    self._dx, self._pdx = self._pdx, self._dx
    self._y, self._py = self._py, self._y
    self._dist, self._pdist = self._pdist, self._dist

  def __init_dist(self, batch_size: int, output_size: int, input_size: int):
    tup = (batch_size, output_size, input_size)
    if tup not in RBF.__dists:
      RBF.__dists[tup] = np.empty(
          (batch_size, output_size, input_size), dtype=np.float32)
    return RBF.__dists[tup]

  def _lazy_init(self, x: np.ndarray):
    self._x: np.ndarray = x

    initialized = getattr(self, "_dx", None) is not None
    if initialized and self._x.shape == self._dx.shape:
      return

    memorized = getattr(self, "_pdx", None) is not None
    if memorized and self._x.shape == self._pdx.shape:
      self.__switch_buffers()
      return

    if initialized:
      self._pdx = self._dx
      self._py = self._y
      self._pdist = self._dist

    batch_size: int = self._x.shape[0]

    self._y: np.ndarray = np.empty(
        (batch_size, self.output_size), dtype=np.float32)
    self._dx: np.ndarray = np.empty(self._x.shape, dtype=np.float32)
    self._dist = self.__init_dist(
        batch_size, self.output_size, self.input_size)

  def forward(self, x: np.ndarray) -> np.ndarray:
    self._lazy_init(x)

    np.subtract(self._x[:, None, :], self._v.T, out=self._dist)
    self._dist **= 2
    self._dist.sum(axis=2, out=self._y)

    self._y *= self._gamma
    np.exp(self._y, out=self._y)

    return self._y

  def backward(self, dy: np.ndarray) -> np.ndarray:
    np.multiply(dy, self._y, out=self._y)
    np.subtract(self._v.T[None, :, :], self._x[:, None, :], out=self._dist)

    np.einsum("nk,nkm->nm", self._y, self._dist, out=self._dx)
    np.einsum("nk,nkm->mk", self._y, self._dist, out=self.dv)

    self._dx /= self._sigma2
    np.divide(self.dv, -self._sigma2, out=self.dv)

    return self._dx

  def _free_memory(self):
    if hasattr(self, "_x"):
      del self._x

    if hasattr(self, "_y"):
      del self._y
    if hasattr(self, "_dx"):
      del self._dx
    if hasattr(self, "_dist"):
      del self._dist

    if hasattr(self, "_dv"):
      del self._dv

    self.__dists.clear()


def __test_rbf():
  n = 5
  m = 7
  k = 3
  rbf = RBF(m, k, lambda x, y: np.arange(x * y).reshape(x, y))
  print(rbf(np.arange(n * m).reshape(n, m)))
  print(rbf.backward(np.arange(n * k).reshape(n, k)).shape)


if __name__ == "__main__":
  __test_rbf()
