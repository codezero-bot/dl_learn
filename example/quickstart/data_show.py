# 训练数据可视化

import matplotlib.pyplot as plt
import numpy as np
from basic_model import train_dataloader



classes = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
# 取一个 batch
images, labels = next(iter(train_dataloader))
image = images[0].squeeze(0)  # 去掉通道维度
label = labels[0].item()
print(labels[0].item())
print(f"Shape of label: {labels[0]}")
print(f"Label: {classes[label]}")
plt.imshow(image.numpy(), cmap="gray")
plt.title(f"Label: {label}")
plt.axis("off")
plt.show()