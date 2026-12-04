
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import classification_report

DATASET_PATH = Path(__file__).resolve().parent.parent / "Multi-class Weather Dataset"
BATCH_SIZE = 32
EPOCHS = 3
LR = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])


def load_data():
    dataset = datasets.ImageFolder(DATASET_PATH, transform=transform)
    class_indices = [[] for _ in dataset.classes]
    for index, (_, label) in enumerate(dataset.samples):
        class_indices[label].append(index)

    generator = torch.Generator().manual_seed(42)
    train_indices, test_indices = [], []
    for indices in class_indices:
        permutation = torch.randperm(len(indices), generator=generator).tolist()
        split_index = int(0.8 * len(indices))
        train_indices.extend(indices[position] for position in permutation[:split_index])
        test_indices.extend(indices[position] for position in permutation[split_index:])

    train_data = Subset(dataset, train_indices)
    test_data = Subset(dataset, test_indices)
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE
    )
    return train_loader, test_loader, dataset.classes


def build_model(num_classes):
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT
    )
    for param in model.parameters():
        param.requires_grad = False
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        num_classes,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.classifier[1].parameters(),
        lr=LR
    )
    model.eval()
    return model, criterion, optimizer


def train_model(model, train_loader, criterion, optimizer):
    losses, accuracies = [], []
    for epoch in range(EPOCHS):
        total_loss = 0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        losses.append(total_loss / total)
        accuracies.append(correct / total)
        print(
            f"Epoch: {epoch + 1}, "
            f"Loss: {losses[-1]:.4f}, "
            f"Accuracy: {accuracies[-1]:.4f}"
        )
    return losses, accuracies


def evaluate_model(model, test_loader, class_names):
    model.eval()
    predictions, labels = [], []
    with torch.no_grad():
        for images, batch_labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            predictions.append(outputs.argmax(1).cpu())
            labels.append(batch_labels)

    predictions = torch.cat(predictions)
    labels = torch.cat(labels)
    accuracy = 100 * (predictions == labels).float().mean().item()
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(classification_report(
        labels.numpy(),
        predictions.numpy(),
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=3,
        zero_division=0,
    ))
    return accuracy


def main():
    train_loader, test_loader, class_names = load_data()
    print("Training samples:", len(train_loader.dataset))
    print("Testing samples:", len(test_loader.dataset))
    print("Classes:", class_names)
    model, criterion, optimizer = build_model(len(class_names))
    model.to(DEVICE)
    print("EfficientNet-B0 Model Loaded")
    train_model(
        model,
        train_loader,
        criterion,
        optimizer
    )
    evaluate_model(
        model,
        test_loader,
        class_names,
    )


if __name__ == "__main__":
    main()
