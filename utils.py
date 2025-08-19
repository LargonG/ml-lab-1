import numpy as np
import pandas as pd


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


def get_target_y(df: pd.DataFrame, col: str):
    y_true = df[[col]]
    df.drop(col)
    maxim = y_true.max().max()
    return df.to_numpy(), one_hot(y_true.to_numpy(), n=maxim + 1)


logger = None


def log(s: str):
    global logger
    if logger == None:
        logger = open("log.txt", "w")
    logger.write(s)


def close_logger():
    if logger == None:
        return
    logger.close()
