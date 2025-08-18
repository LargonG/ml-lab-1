import numpy as np
from layer import Layer, Parameters
from abc import abstractmethod


class EmptyParameters(Parameters):
    EMPTY = np.empty(0)

    def __init__(self, layer):
        super().__init__(layer)

    def get(self) -> np.ndarray:
        return self.EMPTY

    def set(self, params: np.ndarray):
        pass

    def gradient(self) -> np.ndarray:
        return self.EMPTY

    def fit(self, delta_x: np.ndarray) -> None:
        pass


class ActivationFunction(Layer):
    def __init__(self,
                 size: int):
        super().__init__(size, size, EmptyParameters)

    @property
    def size(self):
        assert self.input_size == self.output_size
        return self.input_size

    def _lazy_init(self, x: np.ndarray):
        self._x = x
        if not hasattr(self, "_y") or self._y.shape != self._x.shape:
            batch_size = self._x.shape[0]
            self._y = np.zeros((batch_size, self.size))

    @abstractmethod
    def activation_forward(self) -> np.ndarray:
        raise NotImplemented

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._lazy_init(x)
        return self.activation_forward()


class ReLU(ActivationFunction):
    def __init__(self, size: int):
        super().__init__(size)

    def activation_forward(self) -> np.ndarray:
        return np.maximum(0, self._x, out=self._y)

    def backward(self, dy: np.ndarray) -> np.ndarray:
        return np.multiply(self._y, dy, out=self._y)


class Tanh(ActivationFunction):
    def __init__(self, size: int):
        super().__init__(size)

    def activation_forward(self) -> np.ndarray:
        return np.tanh(self._x, out=self._y)

    def backward(self, dy: np.ndarray) -> np.ndarray:
        self._y **= 2
        np.subtract(1, self._y, out=self._y)
        np.multiply(self._y, dy, out=self._y)
        return self._y


class Identity(ActivationFunction):
    def __init__(self, size: int):
        super().__init__(size)

    def activation_forward(self) -> np.ndarray:
        self._y[:] = self._x
        return self._y

    def backward(self, dy: np.ndarray) -> np.ndarray:
        self._y[:] = dy
        return self._y
