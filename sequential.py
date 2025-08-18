import numpy as np
from layer import Layer, Parameters


class SequentialParameters(Parameters):
    def __init__(self, layer):
        super().__init__(layer)

    def get(self) -> np.ndarray:
        values = [layer.parameters().get() for layer in self._layer._layers]
        return np.concatenate(values)

    def set(self, params: np.ndarray) -> None:
        current = params
        for layer in self._layer._layers:
            length = layer.parameters().get().size
            layer.parameters().set(current[:length])
            current = current[length:]

    def gradient(self) -> np.ndarray:
        values = [layer.parameters().gradient()
                  for layer in self._layer._layers]
        return np.concatenate(values)

    def fit(self, delta_x: np.ndarray) -> None:
        current = delta_x
        for layer in self._layer._layers:
            length = layer.parameters().gradient().size
            layer.parameters().fit(current[:length])
            current = current[length:]


class Sequential(Layer):
    def __init__(self,
                 *layers: Layer):
        super().__init__(layers[0].input_size,
                         layers[-1].output_size,
                         SequentialParameters)

        self._layers: list[Layer] = list(layers)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._y = x
        for layer in self._layers:
            self._y = layer(self._y)

        return self._y

    def backward(self, dy: np.ndarray) -> np.ndarray:
        self._dx = dy

        for layer in self._layers[::-1]:
            self._dx = layer.backward(self._dx)

        return self._dx
