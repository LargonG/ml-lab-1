import numpy as np
import pandas as pd


class Dataset:
  def __init__(self, x: np.ndarray, y: np.ndarray):
    self.__x = x
    self.__y = y

  def __len__(self):
    return self.__x.shape[0]

  def __getitem__(self, index):
    return self.__x[index], self.__y[index]


class DataLoader:
  def __init__(self, dataset: Dataset,
               shuffle: bool = False,
               batch_size: int = 1):
    self.__dataset = dataset
    self.__shuffle = shuffle
    self.__batch_size = batch_size

  @property
  def dataset(self):
    return self.__dataset

  def __get_ids(self):
    if self.__shuffle:
      return np.random.choice(len(self.__dataset), len(self.__dataset))
    return np.arange(len(self.__dataset))

  def __iter__(self):
    ids = self.__get_ids()
    for i, _ in enumerate(ids[::self.__batch_size]):
      yield self.__dataset[ids[i*self.__batch_size:min((i + 1) * self.__batch_size, len(ids))]]
