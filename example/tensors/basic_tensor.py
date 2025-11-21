# tensor 基础操作
import torch
import numpy as np

# 创建一个tensor
data = [[1,2],[3,4]]
x_data = torch.tensor(data)
print(data)
print(x_data)


# numpy 转换为 tensor
np_array = np.array(data)
x_np = torch.from_numpy(np_array)
print(np_array)
print(x_np)

# 从其他tensor创建
x_ones = torch.ones_like(x_data)
print(f"Ones Tensor: \n {x_ones} \n")

x_rand = torch.rand_like(x_data, dtype=torch.float)
print(f"Random Tensor: \n {x_rand} \n")


# 根据形状创建tensor
shape = (2,3, )
rand_tensor = torch.rand(shape)
ones_tensor = torch.ones(shape)
zeros_tensor = torch.zeros(shape)

print(f"Random Tensor: \n {rand_tensor} \n")
print(f"Ones Tensor: \n {ones_tensor} \n")
print(f"Zeros Tensor: \n {zeros_tensor} \n")

# tensor 属性

tensor = torch.rand(3,4)
print(f"Shape of tensor: {tensor.shape}")
print(f"Datatype of tensor: {tensor.dtype}")
print(f"Device tensor is stored on: {tensor.device}")

# tensor
# 数据索引和切片操作

tensor = torch.rand(3,4)
print(tensor)
print(f"First row: {tensor[0]}")
print(f"Last row: {tensor[-1]}")
print(f"First column: {tensor[:, 0]}")
print(f"Last column: {tensor[:, -1]}")
print(f"second row: {tensor[1, :]}")
print(f"second column: {tensor[:, 1]}")
"""
：tensor[start:end] 会从 start 位置开始取值，直到但不包括 end；
二维张量用 tensor[row_start:row_end, col_start:col_end]，
还可以省略任一维的切片或加步长（如 start:end:step）。

"""
print(f"second 11111: {tensor[0:2, 0:2]}")



# tensor 运算

# 连接 dim dimension 0 行维度扩展 1 列维度扩展
tensor = torch.cat([tensor, tensor], dim=0)

# 随机创建一个形状为 2x3 的张量，用作矩阵乘法示例
tag_tensor = torch.rand((2,3,))
print(f"tag_tensor: {tag_tensor}")
# 与自身的转置相乘，得到 2x2 的 Gram 矩阵
y1 = tag_tensor @ tag_tensor.T
print(f"y1: {y1}")

y2 = tag_tensor.matmul(tag_tensor.T)
print(f"y2: {y2}")

y3 = torch.rand_like(y1)
print(f"y3: {y3}")
torch.matmul(tag_tensor, tag_tensor.T, out=y3)
print(f"y3: {y3}")


z1 = tag_tensor * tag_tensor
z2 = tag_tensor.mul(tag_tensor)
z3 = torch.rand_like(tag_tensor)
torch.mul(tag_tensor, tag_tensor, out=z3)
print(f"z3: {z3}")
print(f"z1: {z1}")
print(f"z2: {z2}")

# 将张量转换为单个数值

agg = tensor.sum()
agg_item = agg.item()
print(f"agg_item: {agg_item}")

print(f"tag_tensor: {tag_tensor}")

tag_tensor.add_(5)
print(f"tag_tensor: {tag_tensor}")

t = torch.ones(5)
print(f"t: {t}")

n = t.numpy()
print(f"n: {n}")

n= np.ones(5)
t = torch.from_numpy(n)
print(f"t: {t}")
print(f"n: {n}")

np.add(n, 1, out=n)
print(f"n: {n}")
