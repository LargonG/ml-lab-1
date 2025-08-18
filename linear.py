from layer import Layer, Parameters
from typing import Callable
import numpy as np


class LinearParameters(Parameters):
    def __init__(self, layer):
        super().__init__(layer)

    @property
    def _splitter(self):
        return self._layer.input_size * self._layer.output_size

    def get(self) -> np.ndarray:
        return np.vstack([self._layer._w, self._layer._b]).reshape(-1)

    def set(self, params: np.ndarray):
        w = params[:self._splitter].reshape(
            self._layer._w.shape)
        b = params[self._splitter:].reshape(
            self._layer._b.shape)

        self._layer._w[:] = w
        self._layer._b[:] = b

    def gradient(self) -> np.ndarray:
        return np.vstack([self._layer._dw, self._layer._db]).reshape(-1)

    def fit(self, delta_x: np.ndarray):
        dw = delta_x[:self._splitter].reshape(
            self._layer._dw.shape
        )
        db = delta_x[self._splitter:].reshape(self._layer._db.shape)

        self._layer._w += dw
        self._layer._b += db


class Linear(Layer):
    def __init__(self,
                 input_size: int,
                 output_size: int,
                 initial_function: Callable[[int, int], np.ndarray]):
        super().__init__(input_size, output_size, LinearParameters)

        self._w: np.ndarray = initial_function(input_size, output_size)
        self._dw: np.ndarray = np.zeros((input_size, output_size))

        self._b: np.ndarray = np.zeros(output_size)
        self._db: np.ndarray = np.zeros(output_size)

    def _lazy_init(self, x: np.ndarray):
        self._x = x
        if not hasattr(self, "_y") or not hasattr(self, "_dx") or self._x.shape != self._dx.shape:
            batch_size = self._x.shape[0]
            self._y = np.zeros((batch_size, self.output_size))
            self._dx = np.zeros(self._x.shape)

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
        np.dot(self._x.T, dy, out=self._dw)

        # <=> self._db = dy.sum(0)
        np.sum(dy, axis=0, out=self._db)

        return self._dx


def __test_linear():
    linear = Linear(100, 2, lambda x, y: np.random.rand(x, y))
    print(linear(np.ones((1, 100))))

    linear2 = Linear(100, 3, lambda x, y: np.ones((x, y)))
    print(linear2(np.ones((2, 100))))


if __name__ == "__main__":
    __test_linear()
