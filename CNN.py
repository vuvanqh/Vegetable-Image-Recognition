import torch
import torch.nn as nn

class CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # shape/#features/#kernel_size
        self.layer1 = nn.Sequential(
                      nn.Conv2d(3,8,5),
                      nn.BatchNorm2d(8), #makes the learning process faster/ more smooth - why?
                      nn.ReLU()
        ) #(8,124,124)
        self.layer2 = nn.Sequential(
                      nn.Conv2d(8,16,5), #(16, 124,124) -> (16, 62,62)
                      nn.BatchNorm2d(16),
                      nn.ReLU()
        )
        self.layer3 = nn.Sequential(
                      nn.Conv2d(16,32,5), #(32,58,58)
                      nn.BatchNorm2d(32),
                      nn.ReLU()
        )
        self.layer4 = nn.Sequential(
                      nn.Conv2d(32, 64, 3), #(64,56,56) -> (64,28,28)
                      nn.BatchNorm2d(64),
                      nn.ReLU()
        )
        self.layer5 = nn.Sequential(
                      nn.Conv2d(64, 128, 3), #(128,26,26) -> (128,13,13)
                      nn.BatchNorm2d(128),
                      nn.ReLU()
        )
        self.layer6 = nn.Sequential(
                      nn.Conv2d(128, 256, 3), #(256,11,11) -> (256,5,5)
                      nn.BatchNorm2d(256),
                      nn.ReLU()
        )

        self.pool = nn.MaxPool2d(2, 2)  # (8,62,62)

        self.fc1 = nn.Sequential(
                   nn.Linear(256 * 5 * 5, 2048),
                   nn.ReLU(),
                   nn.Dropout(0.5)
        )# 24 * 13 * 13 = 4056
        self.fc2 = nn.Sequential(
                   nn.Linear(2048,512),
                   nn.ReLU(),
                   nn.Dropout(0.5)
        )
        self.fc3 = nn.Sequential(
                   nn.Linear(512,128),
                   nn.ReLU(),
                   nn.Dropout(0.5)
        )
        self.fc4 = nn.Linear(128,num_classes)


    def forward(self, data):
        data = self.layer1(data)
        data = self.pool(self.layer2(data))
        data = self.layer3(data)
        data = self.pool(self.layer4(data))
        data = self.pool(self.layer5(data))
        data = self.pool(self.layer6(data))

        data = torch.flatten(data,1)

        data = self.fc1(data)
        data = self.fc2(data)
        data = self.fc3(data)
        data = self.fc4(data)
        return data