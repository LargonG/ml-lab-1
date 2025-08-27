from typing import Callable
import numpy as np
from activation_function import ActivationFunction
from layer import Layer
from loss_function import LossFunction
from sequential import Sequential


class Model:
  """
  Представляет из себя модель нейронной сети
  В нём содержится как сама архитектура с весами, так и функция ошибки
  """

  def __init__(self,
               arch: Layer,
               loss: LossFunction,
               name: str) -> None:
    self._arch = arch
    self._loss = loss
    self._name = name
    self._filename = f"out/{self._name}.dat".\
        replace("|", " ").replace(":", "-")

  @property
  def filename(self):
    return self._filename

  @property
  def arch(self):
    return self._arch

  @property
  def loss(self):
    return self._loss

  @property
  def parameters(self):
    return self._arch.parameters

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

  def save(self):
    self.arch.parameters.get().tofile(self._filename)

  def load(self):
    self._arch.parameters.set(np.fromfile(self._filename, dtype=np.float32))

  def __str__(self) -> str:
    return self._name


def create(
        name: str,
        arch: Callable[[int, int], Layer],
        afunc: Callable[[int], ActivationFunction],
        loss: LossFunction,
        input_size: int,
        output_size: int,
        hids: int = 0,
        hid_size: int = 0,
):
  layers = [
      arch(input_size, output_size if hids == 0 else hid_size),
      afunc(output_size if hids == 0 else hid_size)
  ]

  layers = []
  if hids == 0:
    layers.append(arch(input_size, output_size))
  else:
    layers.append(arch(input_size, hid_size))
    layers.append(afunc(hid_size))

    for it in range(hids - 1):
      layers.append(arch(hid_size, hid_size))
      layers.append(afunc(hid_size))

    layers.append(arch(hid_size, output_size))

  return Model(Sequential(*layers), loss, name)
