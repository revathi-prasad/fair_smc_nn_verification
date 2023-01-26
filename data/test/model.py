import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.w1 = torch.nn.Parameter(torch.tensor([[1],[-1]]).double(), requires_grad=True)
        self.b1 = torch.nn.Parameter(torch.tensor([-0.5,0.5]).double(), requires_grad=True)
        self.w2 = torch.nn.Parameter(torch.tensor([[1, -1]]).double(), requires_grad=True)
        self.b2 = torch.nn.Parameter(torch.tensor([0.5]).double(), requires_grad=True)
        self.w3 = torch.nn.Parameter(torch.tensor([[0], [1]]).double(), requires_grad=True)
        self.b3 = torch.nn.Parameter(torch.tensor([0, -0.51]).double(), requires_grad=True)

    def forward(self, x):
        #  print(x)
        x = torch.matmul(x, self.w1.T) + self.b1
        x = F.relu(x)
        #  print(x)
        x = torch.matmul(x, self.w2.T) + self.b2
        x = F.relu(x)
        #  print(x)

        x = torch.matmul(x, self.w3.T) + self.b3
        #  print(x)
        return x

m = Net()
x = torch.tensor([[0], [0.51], [1]]).double()
#  x = torch.tensor([[0,0]]).double()
#  print(m.state_dict())

torch.save(m.state_dict(), "model/test_shine.pt")
