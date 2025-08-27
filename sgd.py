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

    if np.isnan(delta).any():
      if debug:
        print(f"nan found: {delta}")
      break

    model.parameters.fit(delta)

    if debug and acc != None:
      history.append(acc(model))

    if np.linalg.norm(delta) < eps:
      if debug:
        print(f"delta is too small: {delta}")
      break

    if verbose and debug and __check_percent(epoch, epochs):
      print(f"{__get_percent(epoch, epochs)}% done")
  return history


def adam(
    model: Model,
    X: np.ndarray,
    Y: np.ndarray,
    batch_size: int,
    epochs: int = 1000,
    lr: float = 0.01,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    debug: bool = False,
    verbose: bool = False,
    acc: None | Callable[[Model], float] = None
) -> list[float]:
  dim = model.parameters.size

  m = np.zeros(dim, dtype=np.float32)
  m_ = np.empty(dim, dtype=np.float32)
  v = np.zeros(dim, dtype=np.float32)
  v_ = np.empty(dim, dtype=np.float32)

  delta = np.zeros(dim, dtype=np.float32)

  history: list[float] = []

  for epoch in range(epochs):
    x_batch, y_batch = __get_batch(X, Y, batch_size)

    model.step(x_batch, y_batch)

    g = model.parameters.gradient()

    m *= b1
    m += (1 - b1) * g
    v *= b2
    v += (1 - b2) * (g ** 2)

    it = epoch + 1

    np.divide(m, 1 - b1 ** it, out=m_)
    np.divide(v, 1 - b2 ** it, out=v_)

    delta -= lr * m_ / (np.sqrt(v_) + eps)

    if np.isnan(delta).any():
      if debug:
        print(f"nan found: {delta}")
      break

    model.parameters.fit(delta)

    if debug and acc != None:
      history.append(acc(model))

    if np.linalg.norm(delta) < eps:
      if debug:
        print(f"delta is too small: {delta}")
      break

    if verbose and debug and __check_percent(epoch, epochs):
      print(f"{__get_percent(epoch, epochs)}% done")

  return history


def rms_prop(
    model: Model,
    X: np.ndarray,
    Y: np.ndarray,
    batch_size: int = 100,
    epochs: int = 2000,
    lr: float = 0.01,
    gamma: float = 0.01,
    eps: float = 1e-4,
    debug: bool = False,
    verbose: bool = False,
    acc: None | Callable[[Model], float] = None
):
  history: list[float] = []

  dim = model.parameters.size

  G = np.zeros(dim, dtype=np.float32)

  for epoch in range(epochs):
    x_batch, y_batch = __get_batch(X, Y, batch_size)

    model.step(x_batch, y_batch)

    g = model.parameters.gradient()

    G *= gamma
    G += (1 - gamma) * (g ** 2)

    delta = -lr * g / (np.sqrt(G) + eps)

    if np.isnan(delta).any():
      if debug:
        print(f"found nan: {delta}")
      break

    model.parameters.fit(delta)

    if debug and acc is not None:
      history.append(acc(model))

    if np.linalg.norm(delta) < eps:
      if debug:
        print(f"delta is too small: {delta}")
      break

    if debug and verbose and __check_percent(epoch, epochs):
      print(f"{__get_percent(epoch, epochs)}% done")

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
