import numpy as np
import typing as tp
import module as nn


def softmax(logits: np.ndarray):
  m = np.max(logits, axis=1, keepdims=True)
  ex = np.exp(logits - m)
  return ex / ex.sum(axis=1, keepdims=True)


def logsoftmax(logits: np.ndarray):
  m = np.max(logits, axis=1, keepdims=True)
  xm = logits - m
  ex = np.exp(xm)
  return xm - np.log(ex.sum(axis=1, keepdims=True))


class CrossEntropy:
  def __init__(self):
    pass

  def forward(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    logprobs = logsoftmax(x)
    result = -1 * (y * logprobs).sum(axis=1)
    return result

  def __call__(self, logits: np.ndarray, y: np.ndarray):
    return np.mean(self.forward(logits, y))

  def backward(self, x: np.ndarray, y: np.ndarray):
    probs = softmax(x)
    return probs - y
