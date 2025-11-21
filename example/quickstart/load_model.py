"""
模型加载
"""
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from neural_network_model import NeuralNetwork
from basic_model_data import test_dataloader

# 获取设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 定义模型
model = NeuralNetwork().to(device)
print(f"Model structure: {model}\n\n")
for name, param in model.named_parameters():
    print(f"Parameter {name}: {param.shape}")
# 加载参数
state_dict = torch.load("image_recognition_model2.pth", map_location=device, weights_only=False)
model.load_state_dict(state_dict)

# 打印模型结构
print(f"Model structure: {model}\n\n")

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

# 切换模型模式
model.eval()
with torch.no_grad():
    for batch_idx, (x, y) in enumerate(test_dataloader):
        x, y = x.to(device), y.to(device)
        pred = model(x)
        predicted_logits = pred.argmax(1)
        is_correct = predicted_logits == y
        pred_actual = "correct" if is_correct[0].item() else "incorrect"
        predicted = classes[predicted_logits[0].item()]
        actual = classes[y[0].item()]
        print(
            f"Batch {batch_idx} → Predicted: '{predicted}', Actual: '{actual}', "
            f"result: {pred_actual}"
        )
        if batch_idx == 4:  # 只看前 5 个 batch，可按需调整
            break