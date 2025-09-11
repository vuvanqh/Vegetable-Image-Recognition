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
        ) #(8,196,196)
        self.layer2 = nn.Sequential(
                      nn.Conv2d(8,16,5), #(16, 192,192) -> (16, 96,96)
                      nn.BatchNorm2d(16),
                      nn.ReLU()
        )
        self.layer3 = nn.Sequential(
                      nn.Conv2d(16,32,5), #(32,92,92)
                      nn.BatchNorm2d(32),
                      nn.ReLU()
        )
        self.layer4 = nn.Sequential(
                      nn.Conv2d(32, 64, 3), #(64,90,90) -> (64,45,45)
                      nn.BatchNorm2d(64),
                      nn.ReLU()
        )
        self.layer5 = nn.Sequential(
                      nn.Conv2d(64, 128, 3), #(128,43,43) -> (128,21,21)
                      nn.BatchNorm2d(128),
                      nn.ReLU()
        )
        self.layer6 = nn.Sequential(
                      nn.Conv2d(128, 256, 3), #(256,19,19) -> (256,9,9)
                      nn.BatchNorm2d(256),
                      nn.ReLU()
        )
        self.layer7 = nn.Sequential(
            nn.Conv2d(256, 512, 3),  # (512,7,7) -> (512,3,3)
            nn.BatchNorm2d(512),
            nn.ReLU(),
        )

        self.pool = nn.MaxPool2d(2, 2)
        self.avgPool = nn.AdaptiveAvgPool2d((1, 1))

        '''
        # POOLING APPROACH
        # self.pool = nn.MaxPool2d(2, 2)  # (8,62,62)
        # self.fc1 = nn.Sequential(
        #            nn.Linear(512 * 3 * 3, 2048),
        #            nn.ReLU(),
        #            nn.Dropout(0.3)
        # )# 24 * 13 * 13 = 4056
        # self.fc2 = nn.Sequential(
        #            nn.Linear(2048,512),
        #            nn.ReLU(),
        #            nn.Dropout(0.3)
        # )
        # self.fc3 = nn.Sequential(
        #            nn.Linear(512,128),
        #            nn.ReLU(),
        #            nn.Dropout(0.3)
        # )
        # self.fc4 = nn.Linear(128,num_classes)
        '''

        #AVG POOLING APPROACH - compresses into 1 feature
        self.fc1 = nn.Sequential(
                   nn.Linear(512, 128),
                   nn.ReLU(),
                   nn.Dropout(0.3)
        )
        self.fc2 = nn.Sequential(
                   nn.Linear(256,128),
                   nn.ReLU(),
                   nn.Dropout(0.3)
        )
        self.fc3 = nn.Linear(128,num_classes)

    def forward(self, data):
        data = self.layer1(data)
        data = self.pool(self.layer2(data))
        data = self.layer3(data)
        data = self.pool(self.layer4(data))
        data = self.pool(self.layer5(data))
        data = self.pool(self.layer6(data))
        data = self.pool(self.layer7(data))

        data = self.avgPool(data)
        data = torch.flatten(data, 1)

        data = self.fc1(data)
        #data = self.fc2(data)
        data = self.fc3(data)
        #data = self.fc4(data)
        return data