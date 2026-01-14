import numpy as np


def SoftMax(x: np.ndarray, axis=0):
    x = x - np.max(x, axis=axis, keepdims=True)  # 稳定技巧：减去最大值
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


if __name__ == '__main__':
    x = np.array([1.0, 2.0, 3.0])
    print(SoftMax(x))
    print(np.sum(SoftMax(x)))
