import numpy as np


def cross_entropy(probs, y_onehot):
    """
    probs: (C,) 或 (N,C)  softmax后的概率
    y_onehot: 同shape       one-hot标签
    """
    # 为了避免log(0)，使用clip限制min和max
    eps = 1e-12
    probs = np.clip(probs, eps, 1.0)
    return -np.sum(y_onehot * np.log(probs))


if __name__ == '__main__':
    # 正确标签：类别2
    y = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=float)

    p_good = np.array([0.01, 0.01, 0.90, 0.01, 0.01, 0.01, 0.02, 0.01, 0.02])
    p_bad = np.array([0.20, 0.20, 0.05, 0.10, 0.10, 0.10, 0.05, 0.10, 0.10])

    print(cross_entropy(p_good, y))  # 小
    print(cross_entropy(p_bad, y))  # 大
