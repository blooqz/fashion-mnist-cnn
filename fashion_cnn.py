"""
Fashion-MNIST Classification using Convolutional Neural Networks
Author: Faisal Almutlaq
Course: AI 100 - Midterm Project
Date: March 2026

This script trains and evaluates CNN models on the Fashion-MNIST dataset
for clothing item classification (10 categories).
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import time
import os

# ============================================================
# Configuration
# ============================================================
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_DIR = "results"

os.makedirs(SAVE_DIR, exist_ok=True)

# Class labels for Fashion-MNIST
CLASS_NAMES = [
    "T-shirt/Top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle Boot"
]

# ============================================================
# Data Loading and Preprocessing
# ============================================================
def load_data():
    """Load Fashion-MNIST with data augmentation for training."""

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    train_dataset = datasets.FashionMNIST(
        root="./data", train=True, download=True, transform=train_transform
    )
    test_dataset = datasets.FashionMNIST(
        root="./data", train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples:     {len(test_dataset)}")
    print(f"Image shape:      1 x 28 x 28 (grayscale)")
    print(f"Number of classes: {len(CLASS_NAMES)}")

    return train_loader, test_loader


# ============================================================
# Model Definitions
# ============================================================

class BasicCNN(nn.Module):
    """
    A straightforward CNN with two convolutional blocks
    followed by fully connected layers. Serves as our baseline.
    """
    def __init__(self):
        super(BasicCNN, self).__init__()

        self.conv_layers = nn.Sequential(
            # Block 1: 1 -> 32 feature maps
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 2: 32 -> 64 feature maps
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


class ImprovedCNN(nn.Module):
    """
    A deeper CNN with batch normalization, more filters,
    and heavier dropout. This is our improved model.
    """
    def __init__(self):
        super(ImprovedCNN, self).__init__()

        self.conv_layers = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25),
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


# ============================================================
# Training and Evaluation Functions
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer):
    """Train for a single epoch, return average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def evaluate(model, loader, criterion):
    """Evaluate on test set, return loss, accuracy, all predictions and labels."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def train_model(model, train_loader, test_loader, model_name="Model"):
    """Full training loop with logging."""
    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"Device: {DEVICE}")
    print(f"{'='*60}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history = {
        "train_loss": [], "train_acc": [],
        "test_loss": [], "test_acc": []
    }

    start_time = time.time()

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(f"  Epoch [{epoch+1:2d}/{EPOCHS}]  "
              f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  |  "
              f"Test Loss: {test_loss:.4f}  Test Acc: {test_acc:.4f}")

    elapsed = time.time() - start_time
    print(f"Training completed in {elapsed:.1f} seconds")

    # Final evaluation for detailed metrics
    _, final_acc, preds, labels = evaluate(model, test_loader, criterion)
    print(f"\nFinal Test Accuracy: {final_acc*100:.2f}%")

    return history, preds, labels, final_acc


# ============================================================
# Visualization Functions
# ============================================================

def plot_training_curves(history, model_name, filename):
    """Plot loss and accuracy curves side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=4)
    ax1.plot(epochs, history["test_loss"], "r-o", label="Test Loss", markersize=4)
    ax1.set_title(f"{model_name} - Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Accuracy", markersize=4)
    ax2.plot(epochs, history["test_acc"], "r-o", label="Test Accuracy", markersize=4)
    ax2.set_title(f"{model_name} - Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


def plot_confusion_matrix(labels, preds, model_name, filename):
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


def plot_sample_predictions(model, test_loader, model_name, filename):
    """Show a grid of sample predictions with correct/incorrect coloring."""
    model.eval()
    images, labels = next(iter(test_loader))
    images, labels = images.to(DEVICE), labels.to(DEVICE)

    with torch.no_grad():
        outputs = model(images)
        _, preds = torch.max(outputs, 1)

    fig, axes = plt.subplots(3, 5, figsize=(14, 8))
    fig.suptitle(f"Sample Predictions - {model_name}", fontsize=14)

    for i, ax in enumerate(axes.flat):
        img = images[i].cpu().squeeze().numpy()
        # Undo normalization for display
        img = img * 0.3530 + 0.2860
        ax.imshow(img, cmap="gray")

        true_label = CLASS_NAMES[labels[i].item()]
        pred_label = CLASS_NAMES[preds[i].item()]
        color = "green" if labels[i] == preds[i] else "red"

        ax.set_title(f"True: {true_label}\nPred: {pred_label}", fontsize=8, color=color)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")


def plot_comparison(hist_basic, hist_improved):
    """Compare both models on one chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, EPOCHS + 1)

    ax1.plot(epochs, hist_basic["test_acc"], "b-o", label="Basic CNN", markersize=4)
    ax1.plot(epochs, hist_improved["test_acc"], "r-s", label="Improved CNN", markersize=4)
    ax1.set_title("Test Accuracy Comparison")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, hist_basic["test_loss"], "b-o", label="Basic CNN", markersize=4)
    ax2.plot(epochs, hist_improved["test_loss"], "r-s", label="Improved CNN", markersize=4)
    ax2.set_title("Test Loss Comparison")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: model_comparison.png")


def print_classification_report(labels, preds, model_name):
    """Print per-class precision, recall, f1-score."""
    print(f"\nClassification Report - {model_name}:")
    print("-" * 60)
    report = classification_report(labels, preds, target_names=CLASS_NAMES)
    print(report)
    return report


# ============================================================
# Main Execution
# ============================================================

if __name__ == "__main__":
    print("Fashion-MNIST Classification with CNNs")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Using device: {DEVICE}")
    print()

    # Load data
    train_loader, test_loader = load_data()

    # --- Model 1: Basic CNN ---
    basic_model = BasicCNN().to(DEVICE)
    total_params = sum(p.numel() for p in basic_model.parameters())
    print(f"\nBasic CNN parameters: {total_params:,}")

    hist_basic, preds_basic, labels_basic, acc_basic = train_model(
        basic_model, train_loader, test_loader, "Basic CNN"
    )
    report_basic = print_classification_report(labels_basic, preds_basic, "Basic CNN")

    # --- Model 2: Improved CNN ---
    improved_model = ImprovedCNN().to(DEVICE)
    total_params = sum(p.numel() for p in improved_model.parameters())
    print(f"\nImproved CNN parameters: {total_params:,}")

    hist_improved, preds_improved, labels_improved, acc_improved = train_model(
        improved_model, train_loader, test_loader, "Improved CNN"
    )
    report_improved = print_classification_report(labels_improved, preds_improved, "Improved CNN")

    # --- Generate all plots ---
    print("\nGenerating visualizations...")
    plot_training_curves(hist_basic, "Basic CNN", "basic_cnn_curves.png")
    plot_training_curves(hist_improved, "Improved CNN", "improved_cnn_curves.png")
    plot_confusion_matrix(labels_basic, preds_basic, "Basic CNN", "basic_cnn_cm.png")
    plot_confusion_matrix(labels_improved, preds_improved, "Improved CNN", "improved_cnn_cm.png")
    plot_sample_predictions(basic_model, test_loader, "Basic CNN", "basic_cnn_samples.png")
    plot_sample_predictions(improved_model, test_loader, "Improved CNN", "improved_cnn_samples.png")
    plot_comparison(hist_basic, hist_improved)

    # --- Summary ---
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Basic CNN    Test Accuracy: {acc_basic*100:.2f}%")
    print(f"  Improved CNN Test Accuracy: {acc_improved*100:.2f}%")
    print(f"  Improvement: +{(acc_improved - acc_basic)*100:.2f}%")
    print(f"\nAll plots saved to '{SAVE_DIR}/' directory.")
    print("Done!")
