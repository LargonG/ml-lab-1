from typing import Callable
import numpy as np
from model import Model
import utils

generator = np.random.default_rng()


def __get_batch(X: np.ndarray, Y: np.ndarray, batch_size: int):
  N = X.shape[0]
  ids = generator.choice(N, size=batch_size, replace=False)
  return X[ids, :], Y[ids, :]


def __check_percent(epoch: int, epochs: int):
  return epoch % (epochs / 100) == 0


def __get_percent(epoch: int, epochs: int):
  return int(epoch / epochs * 100)


def sgd(model: Model,
        X: np.ndarray,
        Y: np.ndarray,
        batch_size: int = 100,
        epochs: int = 1000,
        lr: float = 1e-4,
        debug: bool = False,
        acc: Callable[[Model], float] | None = None
        ):
  history = []
  for epoch in range(epochs):
    x_batch, y_batch = __get_batch(X, Y, batch_size)
    model.step(x_batch, y_batch)

    delta = -lr * model.parameters.gradient()
    model.parameters.fit(delta)

    if debug and acc != None:
      history.append(acc(model))

    if np.isnan(delta).any():
      if debug:
        print(f"nan found: {delta}")
      break

    if debug and __check_percent(epoch, epochs):
      print(
          f"{__get_percent(epoch, epochs)}% done, accuracy: {utils.accuracy(model.calculate_y(x_batch), y_batch)}")
  return history


def momentum(model: Model,
             X: np.ndarray,
             Y: np.ndarray,
             batch_size: int = 100,
             epochs: int = 1000,
             lr: float = 1e-4,
             decay: float = 1e-2,
             eps: float = 1e-7,
             debug: bool = False,
             verbose: bool = False,
             acc: None | Callable[[Model], float] = None) -> list[float]:
  history: list[float] = []
  delta: np.ndarray = np.zeros(model.parameters.size)
  for epoch in range(epochs):
    x_batch, y_batch = __get_batch(X, Y, batch_size)
    model.step(x_batch, y_batch)

    delta *= decay
    utils.log(f"{model.parameters.gradient()}")
    delta -= lr * model.parameters.gradient()

    utils.log(f"{delta}")
    utils.log(f"{model.parameters.gradient()}")

    model.parameters.fit(delta)

    if debug and acc != None:
      history.append(acc(model))

    if np.isnan(delta).any():
      if debug:
        print(f"nan found: {delta}")
      break

    if np.linalg.norm(delta) < eps:
      if debug:
        print(f"delta is too small: {delta}")
      break

    if verbose and debug and __check_percent(epoch, epochs):
      print(
          f"{__get_percent(epoch, epochs)}% done, accuracy: {utils.accuracy(model.calculate_y(x_batch), y_batch)}")
  return history


if __name__ == "__main__":
  n = 10
  m = 5
  k = 3
  X = np.random.rand(n, m)
  Y = np.random.rand(n, k)
  print(X, Y, sep="\n")
  x, y = __get_batch(X, Y, 3)
  print(x, y, sep="\n")
