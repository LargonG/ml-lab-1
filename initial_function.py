import numpy as np
from abc import ABC, abstractmethod


class InitialFunction(ABC):
    def __init__(self) -> None:
        self._generator = np.random.default_rng()

    def __call__(self, rows: int, cols: int) -> np.ndarray:
        return self.generate(rows, cols)

    @abstractmethod
    def generate(self, rows: int, cols: int) -> np.ndarray:
        raise NotImplemented


class Xavier(InitialFunction):
    def __init__(self) -> None:
        super().__init__()

    def generate(self, rows: int, cols: int) -> np.ndarray:
        x = np.sqrt(6 / (rows + cols))

        return self._generator.uniform(-x, x, size=(rows, cols))


class He(InitialFunction):
    def __init__(self) -> None:
        super().__init__()

    def generate(self, rows: int, cols: int) -> np.ndarray:
        sigma = 2 / rows
        return self._generator.normal(0, sigma, size=(rows, cols))


class Uniform(InitialFunction):
    def __init__(self, low: float, high: float) -> None:
        super().__init__()
        self._low = low
        self._high = high

    def generate(self, rows: int, cols: int) -> np.ndarray:
        return self._generator.uniform(self._low, self._high, size=(rows, cols))
