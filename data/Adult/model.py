from __future__ import print_function
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
# import pandas as pd
from dataloader import FeatureDataset
from torch.utils.data import Dataset

class Net(nn.Module):
    def __init__(self, layer):
        super(Net, self).__init__()
        self.fc = nn.ModuleList()
        self.fc.append(nn.Linear(108, layer[0]))
        for idx in range(1, len(layer)):
            self.fc.append(nn.Linear(layer[idx - 1], layer[idx]))
        self.output = nn.Linear(layer[-1], 1)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        for idx, layer in enumerate(self.fc):
            x = layer(x)
            x = F.relu(x)
        x = self.output(x)
        x = torch.sigmoid(x)
        x = torch.round(x)
        return x

def train(args, model, device, train_loader, optimizer, loss_type, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        # print(output.shape)
        if loss_type == "L2":
            # target = F.one_hot(target, 1).float()
            loss = F.mse_loss(output, target)
        elif loss_type == "BCELoss":
            loss = F.binary_cross_entropy(output, target.reshape(len(target),1))
        else: assert(False)
        loss.backward()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
            if args.dry_run:
                break


def test(model, device, test_loader, loss_type):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            # print(output)
            if loss_type == "L2":
                # test_target = F.one_hot(target, 10).float()
                test_loss = F.mse_loss(output, target, reduction='sum').item()  # sum up batch loss
            elif loss_type == "BCELoss":
                test_loss += F.binary_cross_entropy(output, target.reshape(len(target),1), reduction='sum').item()  # sum up batch loss
            else: assert(False) 
            correct += (output == target.reshape(len(target), 1)).int().sum().numpy()

    test_loss /= len(test_loader.dataset)

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))


def main():
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch Adult Example')
    parser.add_argument('--batch-size', type=int, default=32, metavar='N',
                        help='input batch size for training (default: 64)')
    parser.add_argument('--test-batch-size', type=int, default=1000, metavar='N',
                        help='input batch size for testing (default: 1000)')
    parser.add_argument('--epochs', type=int, default=50, metavar='N',
                        help='number of epochs to train (default: 15)')
    parser.add_argument('--loss', default='BCELoss', choices = ['L2', 'BCELoss'],
                        help='type of loss function (default: cross_entropy)')
    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='learning rate (default:= 0.001)')
    parser.add_argument('--gamma', type=float, default=0.7, metavar='M',
                        help='Learning rate step gamma (default: 0.7)')
    parser.add_argument('--cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--dry-run', action='store_true', default=False,
                        help='quickly check a single pass')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--log-interval', type=int, default=10, metavar='N',
                        help='how many batches to wait before logging training status')
    parser.add_argument('--save-model', default=True,
                        help='For Saving the current Model')
    args = parser.parse_args()
    use_cuda = args.cuda and torch.cuda.is_available()
    print(use_cuda)

    torch.manual_seed(args.seed)

    device = torch.device("cuda" if use_cuda else "cpu")
    print(device)

    # train_kwargs = {'batch_size': args.batch_size}
    # test_kwargs = {'batch_size': args.test_batch_size}
    # if use_cuda:
    #     cuda_kwargs = {'num_workers': 1,
    #                    'pin_memory': True,
    #                    'shuffle': True}
    #     train_kwargs.update(cuda_kwargs)
    #     test_kwargs.update(cuda_kwargs)

    dataset1 = "/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/Adult/adult_train.csv"
    dataset2 = "/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/Adult/adult_test.csv"

    featureset = FeatureDataset(dataset1)
    train_loader = torch.utils.data.DataLoader(featureset, batch_size = 32, shuffle = True)
    featureset_test = FeatureDataset(dataset2)
    test_loader = torch.utils.data.DataLoader(featureset_test, batch_size = len(featureset_test), shuffle = False)
    
    model = Net([32]).to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, weight_decay=1e-4)

    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
    for epoch in range(1, args.epochs + 1):
        train(args, model, device, train_loader, optimizer, args.loss, epoch)
        test(model, device, test_loader, args.loss)
        scheduler.step()

    if args.save_model:
        traced_script_module = torch.jit.script(model)
        traced_script_module.save("/Users/revathiprasad/Documents/GitHub/smc_nn_verification/data/Adult/model/net_32.pt")


if __name__ == '__main__':
    main()
