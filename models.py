import torch
import torch.nn as nn
import numpy as np

class LogisticNN(nn.Module):
    def __init__(self, input_dim, seed_opt=None, normalize_weights=True):
        super().__init__()
        if seed_opt is not None:
            torch.manual_seed(seed_opt)
        else:
            torch.manual_seed(np.random.randint(0, 10000))
        # Parameter vector
        #self.w = nn.Parameter(torch.randn(input_dim, 1))
        #self.b = nn.Parameter(torch.zeros(1))
        self.w = nn.Parameter(torch.zeros(input_dim, 1))   # start at null model
        self.b = nn.Parameter(torch.zeros(1))
        if normalize_weights:
            self.w.data /= input_dim**0.5

    def forward(self, x):
        return x @ self.w + self.b  # logit output


class One_Layer_NN(nn.Module):
    def __init__(self, input_dim, h=10, seed_opt=None):
        super().__init__()
        if seed_opt is not None:
            torch.manual_seed(seed_opt)
        else:
            torch.manual_seed(np.random.randint(0, 10000))
        self.fc1 = nn.Linear(input_dim, h)
        self.fc2 = nn.Linear(h, 1)

    def forward(self, x):
        hidden = torch.relu(self.fc1(x))
        return self.fc2(hidden)


class Two_Layer_NN(nn.Module):
    def __init__(self, input_dim, h1=10, h2=10, seed_opt=None):
        super().__init__()
        if seed_opt is not None:
            torch.manual_seed(seed_opt)
        else:
            torch.manual_seed(np.random.randint(0, 10000))
        self.fc1 = nn.Linear(input_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 1)

    def forward(self, x):
        x = torch.nn.functional.elu(self.fc1(x))
        x = torch.nn.functional.elu(self.fc2(x))
        return self.fc3(x)