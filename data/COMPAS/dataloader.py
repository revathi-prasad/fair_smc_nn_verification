from __future__ import print_function
import argparse
import torch
from torch.utils.data import Dataset
import pandas as pd

class FeatureDataset(Dataset):
    def __init__(self, file_name):
        train_df = pd.read_csv(file_name)
        x_t= train_df.iloc[1:, 1:67].values
        y_t= train_df.iloc[1:, 67].values

        self.x_train = torch.tensor(x_t, dtype=torch.float32)
        self.y_train = torch.tensor(y_t, dtype=torch.float32)

    def __len__(self):
        return len(self.y_train)

    def __getitem__(self, idx):
        return self.x_train[idx], self.y_train[idx]