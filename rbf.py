import numpy as np
from layer import Layer, Parameters
from typing import Callable


class RBFParameters(Parameters):
    def __init__(self, layer):
        super().__init__(layer)

    def get(self):
        # self._layer._v : np.ndarray
        return self._layer._v.reshape(-1, copy=True)

    def set(self, params: np.ndarray) -> None:
        self._layer._v[:] = params.reshape(self._layer._v.shape)

    def gradient(self) -> np.ndarray:
        return self._layer._dv.reshape(-1, copy=True)

    def fit(self, delta_x: np.ndarray) -> None:
        dv = delta_x.reshape(self._layer._dv.shape)
        self._layer._v += dv


class RBF(Layer):
    def __init__(self,
                 input_size: int,
                 output_size: int,
                 initial_function: Callable[[int, int], np.ndarray],
                 sigma: float = 4):
        super().__init__(input_size, output_size, RBFParameters)

        self._v: np.ndarray = initial_function(input_size, output_size)
        self._dv: np.ndarray = np.zeros((input_size, output_size))

        self._sigma2 = sigma ** 2
        self._gamma = - 1 / (2 * self._sigma2)

    def _lazy_init(self, x: np.ndarray):
        self._x = x
        if not hasattr(self, "_y") or not hasattr(self, "_dx") or self._x.shape != self._dx.shape:
            batch_size = self._x.shape[0]

            self._y = np.zeros((batch_size, self.output_size))
            self._dx = np.zeros(self._x.shape)

            self._dist = np.zeros(
                (batch_size, self.output_size, self.input_size))

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._lazy_init(x)

        np.subtract(self._x[:, None, :], self._v.T, out=self._dist)
        self._dist **= 2
        np.sum(self._dist, axis=2, out=self._y)

        self._y *= self._gamma
        np.exp(self._y, out=self._y)

        return self._y

    def backward(self, dy: np.ndarray) -> np.ndarray:
        np.multiply(dy, self._y, out=self._y)
        np.subtract(self._v.T[None, :, :], self._x[:, None, :], out=self._dist)

        np.einsum("nk,nkm->nm", self._y, self._dist, out=self._dx)
        np.einsum("nk,nkm->mk", self._y, self._dist, out=self._dv)

        self._dx /= self._sigma2
        self._dv /= -self._sigma2

        return self._dx


def __test_rbf():
    n = 5
    m = 7
    k = 3
    rbf = RBF(m, k, lambda x, y: np.arange(x * y).reshape(x, y))
    print(rbf(np.arange(n * m).reshape(n, m)))
    print(rbf.backward(np.arange(n * k).reshape(n, k)).shape)


if __name__ == "__main__":
    __test_rbf()
