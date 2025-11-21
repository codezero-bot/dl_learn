# 创建神经网路模型

import torch
from torch import nn

# 获取设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {device} device")
# 设置超参数
learning_rate = 1e-3
batch_size = 64
epochs = 5

# 图片铺开一维度长度 也就是 28*28的图片展平成一维784，784原始像素（原始特征层）
input_size = 28*28
# 设置隐藏神经元数量
hidden_size = 1024
# 设置输出类别数量
num_classes = 10

# 定义神经网络模型
class NeuralNetwork(nn.Module):
    """一个用于 MNIST 28x28 图像分类的全连接神经网络。
    """

    def __init__(self):
        super().__init__()
        # 将 2D 图像 (28x28) 展平成 1D 向量
        self.flatten = nn.Flatten()
        # 两个带 ReLU 激活的全连接层 + 输出层
        """
        原始特征层（784个像素值）
        ↓ nn.Linear(784, 512) + ReLU
        第一层特征（512个学习到的特征）
        ↓ nn.Linear(512, 512) + ReLU  
        第二层特征（512个更高级的特征）
        ↓ nn.Linear(512, 10)
        输出层（10个类别分数）
        
        """
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28 * 28, hidden_size),  # 输入层 → 隐藏层
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),      # 隐藏层 → 隐藏层
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes)        # 隐藏层 → 10 类输出
        )

    def forward(self, x):
        """前向传播：平铺图像并依次通过线性+ReLU 堆叠。"""
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits
