import numpy as np


def ReLU(x: np.ndarray):
    # 逐元素应用max函数
    return np.maximum(0, x)


if __name__ == '__main__':
    x = np.array([-2, -1, 0, 3, 5])
    print(ReLU(x))
