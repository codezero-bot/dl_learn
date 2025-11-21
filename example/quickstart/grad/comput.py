import torch
import torch.nn as nn

lin = torch.nn.Linear(3,2)
x = torch.randn(1,3)
print('input: ', x)


print('\n \n weight and Bias parameters before training')

for param in lin.parameters():
    print(param)

y = lin(x)
print('output: ', y)

z = x @ lin.weight.T + lin.bias
print('output: ', z)
