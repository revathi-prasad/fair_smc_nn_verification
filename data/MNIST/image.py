from __future__ import print_function
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR

dataset1 = datasets.MNIST('./', train=True, download=True)
dataset2 = datasets.MNIST('./', train=False, download=True)

for i in range(10):
    image = dataset1[i][0]
    image.save("image/train_{}.jpg".format(i))
    image = dataset2[i][0]
    image.save("image/test_{}.jpg".format(i))
    #  plt.imshow(initState.reshape(28,28))
    #  plt.show()
    #  print(initState)
    #  print(action_idx)
    #  input()


