# 模型训练
import torch
from torch import nn
from neural_network_model import NeuralNetwork
from basic_model_data import train_dataloader, test_dataloader

# 获取设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {device} device")

# 定义模型
model = NeuralNetwork().to(device)
print(f"Model structure: {model}\n\n")

# 定义损失函数 交叉熵误差
"""
交叉熵损失，又叫交叉熵误差（Cross-Entropy Loss/Error）。
在分类任务里，它衡量模型输出的概率分布与真实标签分布之间的差异，值越小表示预测越接近真实类别
"""
loss_fn = nn.CrossEntropyLoss()
# 定义参数优化器
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)


# 定义训练函数
def train(dataloader, model, loss_fn, optimizer):
    """训练模型"""
    # 记录当前 epoch 总样本数，便于日志输出
    size = len(dataloader.dataset)
    # 模型设置为训练模式
    model.train()
    # 遍历数据加载
    for batch, (X, y) in enumerate(dataloader):
        # 将数据与标签移动到计算设备（CPU / GPU）
        X, y = X.to(device), y.to(device)
        # 正向传播：得到模型输出并计算损失
        pred = model(X)
        # 计算损失
        loss = loss_fn(pred, y)
        # 将计算出的误差反向传播，也即更新模型参数对应的梯度
        loss.backward()
        # 使用优化器，按学习率及参数梯度，按照设定SGD算法，更新模型参数
        optimizer.step()
        # 清空上一轮累积的梯度，避免梯度累计
        optimizer.zero_grad()
        if batch % 100 == 0:
            # 每 100 个 batch 打印一次当前损失和已处理样本数
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f} [{current:>5d}/{size:>5d}]")


# 定义测试函数
def test(dataloader, model, loss_fn):
    """测试模型"""
    # 记录总样本数，便于后续计算平均损失
    size = len(dataloader.dataset)
    # 记录总 batch 数，便于后续计算平均损失
    num_batches = len(dataloader)
    # 模型设置为评估模式：关闭 Dropout、BatchNorm 等训练行为

    """
    model 主要有两种模式：
    model.train()：训练模式。启用诸如 Dropout 的随机失活、BatchNorm 的动量更新等训练时才需要的行为。
    model.eval()：评估 / 推理模式。关闭以上训练特性（Dropout 变为恒等，BatchNorm 使用训练好的统计量），确保推理稳定。
    切换模式只需要在合适的位置调用对应方法即可。若你的模型里没有这类层，两个模式的效果是一样的，但最好还是养成习惯，在训练循环里 model.train()，验证或测试阶段 model.eval()。
    """
    model.eval()
    test_loss, correct = 0, 0

    """
    torch.no_grad() 是一个上下文管理器，用来在其内部暂时关闭自动求导。在测试/推理时不需要计算梯度，包裹在 with torch.no_grad(): 中可以：
    1. 避免记录计算图，节省显存和算力；
    2. 防止意外地对参数求梯度或修改模型状态；
    3. 提高推理速度。
    因此在 test 函数里，前向传播和指标统计都放在这个块里，只做纯推理，不产生梯度。
    """
    # 评估阶段不需要梯度，节省显存/算力
    with torch.no_grad():  
        for batch, (X, y) in enumerate(dataloader):
            # 数据移到计算设备
            X, y = X.to(device), y.to(device)
            # 前向传播，累积损失
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            # 统计预测正确的样本数
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
            if batch == 0:
                print(f"Test batch {batch} first logits: {pred[0].detach().cpu().tolist()}")
                print(f"Test batch {batch} first label: {y[0].item()}")
    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")



epochs = 10
for t in range(epochs):
    print(f"Epoch {t+1} \n ----")
    train(train_dataloader, model, loss_fn, optimizer)
    test(test_dataloader, model, loss_fn)

print("model trained and tested  successfully")

torch.save(model.state_dict(), "image_recognition_model2.pth")
print("Saved PyTorch Model State to image_recognition_model.pth")