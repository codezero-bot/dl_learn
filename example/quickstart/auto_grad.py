# 自动微分

import torch

x = torch.ones(5)
y = torch.zeros(3)
w = torch.randn(5, 3, requires_grad=True)
b = torch.randn(3, requires_grad=True)
z = torch.matmul(x, w) + b
loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
print(f"Loss: {loss}")
print(f"Gradient of w: {w}  w-grad:\n {w.grad}")
print(f"Gradient of b: {b}  b-grad:\n {b.grad}")
loss.backward()
print(f"Gradient of x: {x}")
print(f"Gradient of w: {w}  w-grad:\n {w.grad}")
print(f"Gradient of b: {b}  b-grad:\n {b.grad}")






