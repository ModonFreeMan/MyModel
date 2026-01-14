import numpy as np


def Tanh(x: np.ndarray):
    return np.tanh(x)


if __name__ == '__main__':
    x = np.array([-2, -1, 0, 3, 5])
    print(Tanh(x))
