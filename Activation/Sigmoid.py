import numpy as np


def Sigmoid(x: np.ndarray):
    return 1 / (1 + np.exp(-x))


if __name__ == '__main__':
    x = np.array([-2, -1, 0, 3, 5])
    print(Sigmoid(x))
