# 数据集基础操作
# 加载数据
import torch

from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt

training_data = datasets.FashionMNIST(
    root = "data",
    train = True,
    download = True,
    transform = ToTensor(),
)

test_data = datasets.FashionMNIST(
    root = "data",
    train = False,
    download = True,
    transform = ToTensor()
)

labels_map = {
    0: "T-Shirt",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle Boot",
}

# 创建一个 8x8 英寸的图形窗口，用于显示多张图片
figure = plt.figure(figsize=(8,8))
# 设置子图布局：3列3行，共9个子图
cols, rows = 3, 3
# 循环9次，为每个子图位置随机选择并显示一张图片
for i in range(1, cols*rows + 1):
    # 从训练集中随机选择一个样本索引（0 到 len(training_data)-1 之间的随机整数）
    sample_idx = torch.randint(len(training_data), size=(1,)).item()
    # 根据索引获取对应的图片和标签
    img, label = training_data[sample_idx]
    # 在图形中添加子图：rows行cols列，第i个位置
    figure.add_subplot(rows, cols, i)
    # 设置子图标题为对应的标签名称（如 "T-Shirt", "Trouser" 等）
    plt.title(labels_map[label])
    # 关闭坐标轴显示，让图片更清晰
    plt.axis("off")
    # 显示图片：img.squeeze(0) 移除第一个维度（从 1x28x28 变为 28x28）
    # cmap="gray" 指定使用灰度色彩映射
    plt.imshow(img.squeeze(0), cmap="gray")
# 显示整个图形窗口
plt.show()

figure = plt.figure(figsize=(8,8))
cols, rows = 3, 3
for i in range(1, cols*rows + 1):
    sample_idx = torch.randint(len(test_data), size=(1,)).item()
    img, label = test_data[sample_idx]
    figure.add_subplot(rows, cols, i)
    plt.title(labels_map[label])
    plt.axis("off")
    plt.imshow(img.squeeze(0), cmap="gray")
plt.show()

