import numpy as np
from model import Model
import utils

generator = np.random.default_rng()


def get_batch(X: np.ndarray, Y: np.ndarray, batch_size: int):
    N = X.shape[0]
    ids = generator.choice(N, size=batch_size, replace=False)
    return X[ids, :], Y[ids, :]


def sgd(model: Model,
        X: np.ndarray,
        Y: np.ndarray,
        batch_size: int = 100,
        epochs: int = 1000,
        lr: float = 1e-4
        ):
    for epoch in range(epochs):
        x_batch, y_batch = get_batch(X, Y, batch_size)
        model.step(x_batch, y_batch)

        delta = -lr * model.parameters.gradient()
        model.parameters.fit(delta)

        if epoch % (epochs / 100) == 0:
            print(
                f"{int((epoch / epochs) * 100)}% done, accuracy: {utils.accuracy(model.calculate_y(x_batch), y_batch)}")


if __name__ == "__main__":
    n = 10
    m = 5
    k = 3
    X = np.random.rand(n, m)
    Y = np.random.rand(n, k)
    print(X, Y, sep="\n")
    x, y = get_batch(X, Y, 3)
    print(x, y, sep="\n")
