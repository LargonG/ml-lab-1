from abc import ABC, abstractmethod
import numpy as np

import utils


class Parameters(ABC):
    def __init__(self, layer):
        self._layer = layer

    @abstractmethod
    def get(self) -> np.ndarray:
        raise NotImplemented

    @abstractmethod
    def set(self, params: np.ndarray) -> None:
        raise NotImplemented

    @abstractmethod
    def gradient(self) -> np.ndarray:
        raise NotImplemented

    @abstractmethod
    def fit(self, delta_x: np.ndarray) -> None:
        raise NotImplemented


class Layer(ABC):
    def __init__(self,
                 input_size: int,
                 output_size: int,
                 ParametersClass: type[Parameters]):
        self._input_size = input_size
        self._output_size = output_size

        self._parameters = ParametersClass(self)

    @property
    def input_size(self) -> int:
        return self._input_size

    @property
    def output_size(self) -> int:
        return self._output_size

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplemented

    @abstractmethod
    def backward(self, dy: np.ndarray) -> np.ndarray:
        raise NotImplemented

    def __call__(self, x: np.ndarray) -> np.ndarray:
        utils.log(f"{self.__class__} before: {x[0]}\n")
        result = self.forward(x)
        utils.log(f"{self.__class__} after: {result[0]}\n")
        return result

    def parameters(self) -> Parameters:
        return self._parameters
