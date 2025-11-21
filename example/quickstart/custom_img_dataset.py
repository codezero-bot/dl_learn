# 创建自己的数据集
import os
import pandas as pd
from torchvision.io import decode_image
from torch.utils.data import Dataset


class CustomImageDataset(Dataset):
    """
    自定义图像数据集类，继承自 torch.utils.data.Dataset。
    提供图像文件路径和标签的读取功能，支持数据增强和标签转换。
    """
    """
    __init__: 初始化方法, 实例化Dataset类的时候执行一次，用于读取 CSV 文件和设置参数。
    annotations_file: 包含图像文件路径和标签的 CSV 文件路径。
    img_dir: 图像文件所在的目录路径。
    transform: 可选的数据增强操作，应用于图像。
    target_transform: 可选的标签转换操作，应用于标签。
    
    """

    """
    annotations_file csv 文件格式：
        tshirt1.jpg, 0
        tshirt2.jpg, 0
        ...
        ...
        ankleboot999.jpg, 9
    """
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.img_labels = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        """
        获取指定索引的图像和标签。
        idx: 图像索引。
        return: 返回图像和标签。

        假设 idx=5，CSV 中第5行是 "tshirt5.jpg, 0"
        → img_path = "data/images/tshirt5.jpg"
        -> image = 读取的图片 tensor
        -> label = 0
        -> 应用 transform（如果有）：image 可能被转换为 [C, H, W] 格式
        -> 返回 (image, label)
        """
        # 拼接完整图片路径：从self.img_labels.iloc[idx, 0] 从csv文件中读取idx行的第0列的文件名，与与 self.img_dir 拼接得到完整路径
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        # 使用torchvision.io.decode_image 读取图片为tensor
        image = decode_image(img_path)
        # 从csv文件中读取idx行第1列，即标签
        label = self.img_labels.iloc[idx, 1]
        # 如果提供了图像变换操作，则应用变换操作
        if self.transform:
            image = self.transform(image)
        # 如果提供了标签转换操作，则应用转换操作
        if self.target_transform:
            label = self.target_transform(label)
        # 返回图像和标签
        return image, label
        