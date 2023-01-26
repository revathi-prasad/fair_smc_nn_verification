import argparse
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

def test(model_name):
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch MNIST Example')
    parser.add_argument('--test-batch-size', type=int, default=1000, metavar='N',
                        help='input batch size for testing (default: 1000)')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    args = parser.parse_args()
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    test_kwargs = {'batch_size': args.test_batch_size}
    if use_cuda:
        cuda_kwargs = {'num_workers': 1,
                       'pin_memory': True,
                       'shuffle': True}
        test_kwargs.update(cuda_kwargs)

    transform=transforms.Compose([
        transforms.ToTensor()
        ])
    dataset = datasets.MNIST('./', train=False,
                       transform=transform)
    test_loader = torch.utils.data.DataLoader(dataset, **test_kwargs)

    model = torch.jit.load("../../data/MNIST/model/{}".format(model_name), map_location=device)

    model.eval()

    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_target = F.one_hot(target, 10).float()
            test_loss = F.mse_loss(output, test_target, reduction='sum').item()  # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))
    return test_loss, 100. * correct / len(test_loader.dataset)

model = ["net_64.pt", "net_128.pt", "net_256.pt", "net_64_64.pt", "net_128_64.pt", "net_32.pt", "net_32_32.pt", "net_32_32_32.pt", "net_32_32_32_32.pt"]

with open("../Table_training_validation.txt", "w") as f:
    f.write("model_name, loss, accu\n")
    for m in model:
        data = test(m)
        f.write("{}, {}, {}\n".format(m, data[0], data[1]))

