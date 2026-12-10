import torch 
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix


torch.manual_seed(42)
class cnn_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1= nn.Conv2d(1,6,3,1)
        self.conv2= nn.Conv2d(6,16,3,1)
        self.flatten = nn.Flatten()
        self.fc1= nn.Linear(5*5*16,128)
        self.fc2= nn.Linear(128,64)
        self.fc3= nn.Linear(64,10)
        
    def forward(self,x):
        x= F.relu(self.conv1(x))
        x= F.max_pool2d(x,2,2)
        x= F.relu(self.conv2(x))
        x= F.max_pool2d(x,2,2)
        x= self.flatten(x)
        x= F.relu(self.fc1(x))
        x= F.relu(self.fc2(x))
        x= self.fc3(x)
        return F.log_softmax(x,dim=1)
    

model = cnn_model()

criterion  = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

epochs = 10


