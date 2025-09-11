import datetime

import kaggle
import os
import torch
import torchvision as tv
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from CNN import CNN
from PIL import Image
import time


if not os.path.exists("./Vegetable Images"):
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files('misrakahmed/vegetable-image-dataset', path=".", unzip=True)

    print(kaggle.api.dataset_list_files('misrakahmed/vegetable-image-dataset').files)
    kaggle.api.dataset_metadata('misrakahmed/vegetable-image-dataset', path=".")

transform = transforms.Compose([
    transforms.Resize((200,200)),
    #transforms.RandomResizedCrop(128), #should i make it smaller for the efficiency, but at the same time cropping might lead to loss of data
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(), #transforms and normalizes to [0,1]
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])

# tensor = transform(image)
# print(tensor)

test_data = tv.datasets.ImageFolder("./Vegetable Images/test",transform)
train_data = tv.datasets.ImageFolder("./Vegetable Images/train",transform)
validation_data = tv.datasets.ImageFolder("./Vegetable Images/validation",transform)

test_loader = DataLoader(test_data,batch_size = 32, shuffle = False)
train_loader = DataLoader(train_data,batch_size = 32, shuffle = True)
validation_loader = DataLoader(validation_data,batch_size = 32, shuffle = False)
#
# print(type(train_data.classes))
# print(len(train_data.classes))
# stride = how many pixels does it move forward

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cnn = CNN(len(train_data.classes)).to(device)


def cnn_training(epoch=30):
    print("STARTING TRAINING\n")
    loss_function = nn.CrossEntropyLoss()
    #optimizer = optim.Adam(cnn.parameters(), lr=0.001)
    optimizer = optim.SGD(cnn.parameters(), lr = 0.001, momentum=0.9)

    cnn.train()
    start = time.time()
    now = datetime.datetime.now()
    for ep in range(epoch):
        curr_loss = 0.0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = cnn(inputs)

            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()

            curr_loss += loss.item()

        print(f"Epoch: {ep + 1}, Loss: {curr_loss / len(train_loader):.5f}")
    ends = datetime.datetime.now()

    end = time.time()
    elapsed = end-start
    seconds = elapsed%60
    minutes = (elapsed//60)%60
    hours = elapsed//(60*60)

    print(f"\nTraining took {hours:.0f}H::{minutes:.0f}M::{seconds:.0f}s")
    torch.save(cnn.state_dict(), "cnn_model.pth")

def cnn_testing():
    cnn.load_state_dict(torch.load("cnn_model.pth"))
    cnn.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = cnn(inputs)
            predicted_classes = torch.argmax(outputs, dim=1)
            total+=labels.size(0)
            correct += (predicted_classes==labels).sum().item()
    print(f"Test Accuracy: {100*correct/total:.4f}%")

def single_test(img_path):
    cnn.load_state_dict(torch.load("cnn_model.pth"))
    cnn.eval()

    # load one test image
    img = Image.open(img_path).convert("RGB")

    # apply transform and add batch dimension
    input_tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = cnn(input_tensor)  # raw scores (logits)
        predicted_class = torch.argmax(output, dim=1).item()

    print("Predicted:", train_data.classes[predicted_class])

# cnn_training()
# cnn_testing()
single_test(r"C:\Users\Hoang\Downloads\download (1).jpg")