
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

DATASET_PATH = Path(__file__).resolve().parent.parent / "Multi-class Weather Dataset"
IMG_SIZE = 64
EPOCHS = 10
LR = 0.001
BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Module 1: Load Data
def load_data():

    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    dataset = datasets.ImageFolder(DATASET_PATH, transform=tfm)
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

    train_subset = Subset(dataset, train_indices)
    test_subset = Subset(dataset, test_indices)
    print("Classes:", dataset.classes)
    print(f"Training images: {len(train_subset)}, Testing images: {len(test_subset)}")

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE, shuffle=True
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=BATCH_SIZE, shuffle=False
    )

    return train_loader, test_loader, dataset.classes


# Module 2: Build CNN Model
def build_model(num_classes):

    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(8, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.AdaptiveAvgPool2d((7, 7)),
        nn.Flatten(),
        nn.Linear(16 * 7 * 7, num_classes)
    )


# Module 3: Train Model
def train(model, train_loader):

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LR
    )

    losses, accs = [], []

    for epoch in range(1, EPOCHS + 1):

        total_loss, correct, total = 0, 0, 0
        model.train()

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = loss_fn(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)

        losses.append(total_loss / total)
        accs.append(correct / total)

        print(
            f"Epoch {epoch}: loss={losses[-1]:.4f} "
            f"acc={accs[-1]:.4f}"
        )

    return losses, accs


# Module 4: Evaluate Model
def evaluate(model, test_loader, class_names):

    model.eval()
    preds, labels, images = [], [], []

    with torch.no_grad():

        for x, y in test_loader:
            x = x.to(DEVICE)
            preds.append(model(x).argmax(1).cpu())
            labels.append(y)
            images.append(x)

    preds = torch.cat(preds)
    labels = torch.cat(labels)
    images = torch.cat(images)

    print(
        f"Test accuracy: "
        f"{(preds == labels).float().mean().item() * 100:.2f}%"
    )

    print(classification_report(
        labels.numpy(), preds.numpy(),
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=3, zero_division=0
    ))

    return preds, labels, images


# Module 5A: Plot Training
def plot_training(losses, accs):

    plt.figure(figsize=(9, 3.5))

    plt.subplot(1, 2, 1)
    plt.plot(losses, marker='o')
    plt.title('Training loss')
    plt.xlabel('Epoch')

    plt.subplot(1, 2, 2)
    plt.plot(accs, marker='o', color='green')
    plt.title('Training accuracy')
    plt.xlabel('Epoch')

    plt.tight_layout()
    plt.show()


# Module 5B: Plot Confusion Matrix
def plot_confusion(labels, preds, class_names):

    cm = confusion_matrix(
        labels.numpy(),
        preds.numpy(),
        labels=list(range(len(class_names))),
    )

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap='Blues')

    plt.title("Weather CNN confusion matrix")
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")

    plt.xticks(range(len(class_names)), class_names, rotation=35)
    plt.yticks(range(len(class_names)), class_names)

    plt.colorbar(label="Image count")
    plt.tight_layout()
    plt.show()


# Main Program
if __name__ == "__main__":

    torch.manual_seed(42)

    train_loader, test_loader, class_names = load_data()

    model = build_model(len(class_names)).to(DEVICE)
    print(model)

    losses, accs = train(model, train_loader)

    preds, labels, images = evaluate(model, test_loader, class_names)

    plot_training(losses, accs)

    plot_confusion(labels, preds, class_names)

    torch.save(model.state_dict(), "weather_cnn.pth")

    print("Model saved to weather_cnn.pth")
