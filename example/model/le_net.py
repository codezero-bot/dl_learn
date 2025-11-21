import torch
import torch.nn.functional as F


class LeNet(torch.nn.Module):
    """经典 LeNet-5 卷积神经网络，用于 28x28 灰度图像分类。"""

    def __init__(self):
        super(LeNet, self).__init__()
       
        """
        torch.nn.Conv2d 的关键参数说明如下（对应 conv.py 435-448 行）：
            in_channels (int)：输入特征图的通道数，例如灰度图是 1，彩色图是 3。
            out_channels (int)：卷积输出的通道数，也就是卷积核的个数。
            kernel_size (int or tuple)：卷积核大小，单个整数表示正方形核，元组表示高度和宽度。
            stride (int or tuple, 默认 1)：卷积步长，控制卷积核在输入上的滑动间隔。
            padding (int/tuple/str, 默认 0)：在输入四周添加的 padding 宽度，可用整数、元组或字符串（如 'same'）。
            dilation (int or tuple, 默认 1)：膨胀系数，控制卷积核内部元素的间隔，用于空洞卷积。
            groups (int, 默认 1)：分组卷积的分组数；groups = in_channels 等于 Depthwise 卷积。
            bias (bool, 默认 True)：是否学习偏置项；False 时不添加偏置。
            padding_mode (str, 默认 'zeros' )：填充模式，可选 'zeros', 'reflect', 'replicate', 'circular' 等。
        """
         # 第一层卷积：输入一个特征图，输出 6 个特征图，卷积核 5x5（stride=1, padding=0 默认）
        # 输入特征图的通道数，例如灰度图是 1，彩色图是 3。
        self.conv1 = torch.nn.Conv2d(1, 6, 5)
        # 第二层卷积：输入 6 个特征图，输出 16 个特征图，同样使用 5x5 卷积核
        self.conv2 = torch.nn.Conv2d(6, 16, 5)
        # 全连接层 1：将卷积结果展平后映射到 120 维
        self.fc1 = torch.nn.Linear(16 * 6 * 6, 120)
        # 全连接层 2：120 -> 84
        self.fc2 = torch.nn.Linear(120, 84)
        # 输出层：84 -> 10（对应 10 个类别）
        self.fc3 = torch.nn.Linear(84, 10)

    def forward(self, x):
        # Conv1 → ReLU → 2x2 最大池化：提取低级特征并下采样
        x = F.max_pool2d(F.relu(self.conv1(x)), (2, 2))
        # Conv2 → ReLU → 2x2 最大池化：提取更高级特征
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        # 展平成 (batch_size, 特征数) 的二维张量
        x = x.view(-1, self.num_flat_features(x))
        # 三层全连接 + ReLU，最后一层输出 logits
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
    def num_flat_features(self, x):
        """计算卷积特征图展平后的长度。"""
        size = x.size()[1:]  # 排除 batch 维度，只保留通道和空间维
        num_features = 1
        for s in size:
            num_features *= s
        return num_features