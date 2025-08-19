import numpy as np
from layer import Layer, Parameters
from loss_function import LossFunction


class Model:
    """
    Представляет из себя модель нейронной сети
    В нём содержится как сама архитектура с весами, так и функция ошибки
    """

    def __init__(self,
                 arch: Layer,
                 loss: LossFunction) -> None:
        self._arch = arch
        self._loss = loss

    @property
    def arch(self):
        return self._arch

    @property
    def loss(self):
        return self._loss

    @property
    def parameters(self):
        return self._arch.parameters()

    def calculate_loss(self, x: np.ndarray, expected_y: np.ndarray) -> float:
        """
        Считает сумму ошибок
        Нужно для оценки обучения фукнции
        """
        self._x = x
        self._y = self._arch(self._x)

        self._ly = self._loss(self._y, expected_y)
        return float(self._ly.sum())

    def step(self, x: np.ndarray, expected_y: np.ndarray):
        """
        Делает один шаг оптимизации (без fit)
        Используется в фукнциях sgd
        """
        self._x = x
        self._y = self._arch(self._x)

        self._arch.backward(self._loss.backward(self._y, expected_y))

    def calculate_y(self, x: np.ndarray) -> np.ndarray:
        """
        Считает итоговые значения, для некоторого набора данных
        Можно использовать на этапе эксплуатации модели
        """
        self._x = x
        self._y = self._arch(self._x)

        self._sy = self._loss.get_proccessed_y(self._y)
        return self._sy
