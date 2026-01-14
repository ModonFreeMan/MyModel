# 网络训练目标
# 学习数字恒等映射
# 初始化参数随机生成
# 训练方式：随机梯度下降
# 损失函数：交叉熵

import numpy as np
from Activation.ReLU import ReLU
from Activation.SoftMax import SoftMax


# 网络结构定义
class TwoLayerMLP:
    def __init__(self, input_dim=10, hidden_dim=20, output_dim=10):
        """
        输入为 one-hot，10个维度
        隐藏层设定为 20 个维度
        输出层10个维度，用softmax转换为概率
        x(10) -> Linear(W1,b1) -> ReLU -> Linear(W2,b2) -> Softmax -> p(10)
        """
        # 初始化随机种子
        np.random.seed(6666666)

        # 初始化权重和参数
        # W1: (hidden_dim, input_dim)
        # b1: (hidden_dim,)
        # 这里进行了初始化缩放，softmax对大数敏感
        self.W1 = np.random.randn(hidden_dim, input_dim) * 0.01
        # 偏置初始化为0
        self.b1 = np.zeros(hidden_dim)

        # W2: (output_dim, hidden_dim)
        # b2: (output_dim,)
        self.W2 = np.random.randn(output_dim, hidden_dim) * 0.01
        self.b2 = np.zeros(output_dim)

    def forward(self, x):
        # 第一层线性
        z1 = self.W1 @ x + self.b1  # (hidden_dim,)
        h = ReLU(z1)  # (hidden_dim,)

        # 第二层线性
        z2 = self.W2 @ h + self.b2  # (output_dim,)

        # 输出概率
        p = SoftMax(z2)  # (output_dim,)

        return z1, h, z2, p


def one_hot(num: int, dim=10):
    v = np.zeros(dim)
    v[num] = 1.0
    return v


if __name__ == '__main__':
    model = TwoLayerMLP()
    x = one_hot(6, 10)
    _, _, _, p = model.forward(x)
    print(p)
    pred_num = np.argmax(p)
    print(pred_num)
