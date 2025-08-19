import numpy as np


def accuracy(actual_y: np.ndarray, expected_y: np.ndarray) -> float:
    N = expected_y.shape[0]
    cnts: np.ndarray = np.equal(
        np.argmax(actual_y, axis=1), np.argmax(expected_y, axis=1))
    return float(cnts.astype(int).sum() / N)


def one_hot(data: np.ndarray, n: int):
    """
    data: 1d array
    n: number of cols in result
    """
    batch_size = data.shape[0]
    result = np.zeros((batch_size, n))
    result[np.arange(batch_size), data.flatten()] = 1
    return result
