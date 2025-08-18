import numpy as np
from abc import ABC, abstractmethod


class LossFunction(ABC):
    def __init__(self) -> None:
        super().__init__()

    def __call__(self, actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
        return self.forward(actual, expected)

    @abstractmethod
    def get_proccessed_y(self, raw_actual_y: np.ndarray):
        raise NotImplemented

    @abstractmethod
    def forward(self, actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
        raise NotImplemented

    @abstractmethod
    def backward(self, actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
        raise NotImplemented


def soft_arg_max(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=1, keepdims=True)
    ex: np.ndarray = np.exp(x - m)
    return ex / ex.sum(axis=1, keepdims=True)


def log_soft_arg_max(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=1, keepdims=True)
    xm = x - m
    ex: np.ndarray = np.exp(xm)
    result = xm - np.log(ex.sum(axis=1, keepdims=True))
    return result


class CrossEntropy(LossFunction):
    def __init__(self) -> None:
        super().__init__()

    def get_proccessed_y(self, raw_actual_y: np.ndarray):
        return soft_arg_max(raw_actual_y)

    def forward(self, actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
        actual = log_soft_arg_max(actual)
        self._y = -1 * (expected * actual).sum(axis=1)
        return self._y

    def backward(self, actual: np.ndarray, expected: np.ndarray) -> np.ndarray:
        actual = soft_arg_max(actual)
        self._dx = actual - expected
        return self._dx


if __name__ == "__main__":
    v = CrossEntropy()
    n = 10
    m = 5
    k = 3
    input_values = np.random.rand(n, k)

    expected_values = np.zeros((n, k))
    ik = np.random.choice(k, size=n)
    expected_values[np.arange(n), ik] = 1

    print(v(input_values, expected_values))
    print(v.backward(input_values, expected_values))
    print(input_values)
    print(expected_values)
