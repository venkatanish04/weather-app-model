
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

DATASET_PATH = Path(__file__).resolve().parent.parent / "Multi-class Weather Dataset"
DATA_PERCENT = 100
EPOCHS = 10
LR = 0.001
BATCH_SIZE = 64
IMG_SIZE = 64

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_data():

    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                           (0.5, 0.5, 0.5))
    ])

    dataset = datasets.ImageFolder(
        DATASET_PATH,
        transform=tfm
    )

    print("Classes:", dataset.classes)

    train_indices = []
    test_indices = []

    np.random.seed(42)

    # Split each class into 80% training and 20% testing
    for class_id in range(len(dataset.classes)):

        class_indices = [
            i for i, (_, label) in enumerate(dataset.samples)
            if label == class_id
        ]

        np.random.shuffle(class_indices)

        split = int(0.8 * len(class_indices))

        train_indices.extend(class_indices[:split])
        test_indices.extend(class_indices[split:])

    train_subset = Subset(dataset, train_indices)
    test_subset = Subset(dataset, test_indices)

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("Training images:", len(train_subset))
    print("Testing images:", len(test_subset))

    return train_loader, test_loader, dataset.classes


# 3. Build ANN Model
def build_model(num_classes):

    model = nn.Sequential(

        # Input layer
        nn.Flatten(),

        # Single Hidden Layer
        nn.Linear(64 * 64 * 3, 128),
        nn.ReLU(),

        # Output Layer
        nn.Linear(128, num_classes)
    )

    return model

def train(model, train_loader):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR
    )
    losses, accs = [], []
    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (
                outputs.argmax(1) == labels
            ).sum().item()

            total += len(labels)

        losses.append(total_loss / total)
        accs.append(correct / total)

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Loss: {losses[-1]:.4f} "
            f"Accuracy: {accs[-1]:.4f}"
        )

    return losses, accs


#
def evaluate(model, test_loader, class_names):

    model.eval()

    preds, labels = [], []

    with torch.no_grad():

        for images, y in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            preds.append(outputs.argmax(1).cpu())
            labels.append(y)

    preds = torch.cat(preds)
    labels = torch.cat(labels)

    print("\nTest Accuracy:",
          (preds == labels).float().mean().item())

    print("\nClassification Report:")

    print(classification_report(
        labels.numpy(),
        preds.numpy(),
        target_names=class_names,
        digits=3,
        zero_division=0
    ))

    return preds, labels


def plot_training(losses, accs):

    plt.figure()
    plt.plot(losses, marker='o')
    plt.title("Weather ann Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.show()

    plt.figure()
    plt.plot(accs, marker='o')
    plt.title("Weather ann Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.show()



def plot_confusion(labels, preds, class_names):

    cm = confusion_matrix(
        labels.numpy(),
        preds.numpy(),
        labels=list(range(len(class_names)))
    )

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap='Blues')

    plt.title("Weather ann Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.xticks(range(len(class_names)), class_names, rotation=45)
    plt.yticks(range(len(class_names)), class_names)

    plt.colorbar()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    torch.manual_seed(42)
    np.random.seed(42)

    train_loader, test_loader, class_names = load_data()

    model = build_model(len(class_names)).to(DEVICE)

    print(model)

    losses, accs = train(model, train_loader)

    preds, labels = evaluate(model, test_loader, class_names)

    plot_training(losses, accs)

    plot_confusion(labels, preds, class_names)

    torch.save(model.state_dict(), "weather_ann.pth")
    print("ANN Model saved successfully!")
