from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms


# -------------------------
# Configuration
# -------------------------

DATA_DIR = Path("data/merged/CellCycle")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# -------------------------
# Load dataset information
# -------------------------

base_dataset = datasets.ImageFolder(DATA_DIR)

class_names = base_dataset.classes
labels = np.array(base_dataset.targets)

print("Classes:")

for index, class_name in enumerate(class_names):
    count = np.sum(labels == index)
    print(f"{class_name}: {count}")

print(f"\nTotal images: {len(base_dataset)}")


# -------------------------
# Train / validation / test split
# -------------------------

indices = np.arange(len(base_dataset))

train_indices, remaining_indices = train_test_split(
    indices,
    test_size=0.30,
    stratify=labels,
    random_state=RANDOM_SEED
)

val_indices, test_indices = train_test_split(
    remaining_indices,
    test_size=0.50,
    stratify=labels[remaining_indices],
    random_state=RANDOM_SEED
)

print(f"\nTraining images: {len(train_indices)}")
print(f"Validation images: {len(val_indices)}")
print(f"Test images: {len(test_indices)}")


# -------------------------
# Image preprocessing
# -------------------------

train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# -------------------------
# Create datasets
# -------------------------

train_dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=train_transform
)

eval_dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=eval_transform
)

train_subset = Subset(
    train_dataset,
    train_indices
)

val_subset = Subset(
    eval_dataset,
    val_indices
)

test_subset = Subset(
    eval_dataset,
    test_indices
)


# -------------------------
# Balanced training sampler
# -------------------------

train_labels = labels[train_indices]

class_counts = np.bincount(
    train_labels,
    minlength=len(class_names)
)

sample_weights = 1.0 / class_counts[train_labels]

sampler = WeightedRandomSampler(
    weights=torch.tensor(
        sample_weights,
        dtype=torch.double
    ),
    num_samples=len(train_indices),
    replacement=True
)


# -------------------------
# Data loaders
# -------------------------

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    sampler=sampler
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_subset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Check that batches are being loaded correctly
images, targets = next(iter(train_loader))

print(f"\nBatch image shape: {images.shape}")
print(f"Batch label shape: {targets.shape}")
print(f"First 10 labels: {targets[:10]}")


# -------------------------
# CNN model
# -------------------------

class CellCycleCNN(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(
                128,
                num_classes
            )
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)

        return x


# -------------------------
# Device setup
# -------------------------

if torch.backends.mps.is_available():
    device = torch.device("mps")

elif torch.cuda.is_available():
    device = torch.device("cuda")

else:
    device = torch.device("cpu")

print(f"\nUsing device: {device}")


# -------------------------
# Create model
# -------------------------

model = CellCycleCNN(
    num_classes=len(class_names)
).to(device)

print("\nModel:")
print(model)


# -------------------------
# Training setup
# -------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# -------------------------
# Train model
# -------------------------

train_accuracies = []
val_accuracies = []

best_val_accuracy = 0.0

print("\nStarting training...\n")

for epoch in range(EPOCHS):

    # -------------------------
    # Training phase
    # -------------------------

    model.train()

    train_correct = 0
    train_total = 0
    running_loss = 0.0

    for images, targets in train_loader:

        images = images.to(device)
        targets = targets.to(device)

        # Remove gradients from previous batch
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Calculate prediction error
        loss = criterion(
            outputs,
            targets
        )

        # Backpropagation
        loss.backward()

        # Update network parameters
        optimizer.step()

        running_loss += loss.item()

        predictions = outputs.argmax(
            dim=1
        )

        train_correct += (
            predictions == targets
        ).sum().item()

        train_total += targets.size(0)


    train_accuracy = (
        train_correct / train_total
    )


    # -------------------------
    # Validation phase
    # -------------------------

    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, targets in val_loader:

            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)

            predictions = outputs.argmax(
                dim=1
            )

            val_correct += (
                predictions == targets
            ).sum().item()

            val_total += targets.size(0)


    val_accuracy = (
        val_correct / val_total
    )

    train_accuracies.append(
        train_accuracy
    )

    val_accuracies.append(
        val_accuracy
    )

    average_loss = (
        running_loss /
        len(train_loader)
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {average_loss:.4f} | "
        f"Train accuracy: {train_accuracy:.4f} | "
        f"Validation accuracy: {val_accuracy:.4f}"
    )


    # Save best version of the model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            MODEL_DIR / "baseline_cnn.pth"
        )


# -------------------------
# Load best model
# -------------------------

model.load_state_dict(
    torch.load(
        MODEL_DIR / "baseline_cnn.pth",
        map_location=device
    )
)

model.eval()


# -------------------------
# Test model
# -------------------------

all_predictions = []
all_targets = []

with torch.no_grad():

    for images, targets in test_loader:

        images = images.to(device)
        targets = targets.to(device)

        outputs = model(images)

        predictions = outputs.argmax(
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_targets.extend(
            targets.cpu().numpy()
        )


# -------------------------
# Classification metrics
# -------------------------

print("\nTest classification report:\n")

print(
    classification_report(
        all_targets,
        all_predictions,
        target_names=class_names,
        zero_division=0
    )
)


# -------------------------
# Confusion matrix
# -------------------------

ConfusionMatrixDisplay.from_predictions(
    all_targets,
    all_predictions,
    display_labels=class_names,
    xticks_rotation=45
)

plt.title(
    "Cell Cycle Classification - Test Set"
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print(
    "\nConfusion matrix saved to "
    "results/confusion_matrix.png"
)


# -------------------------
# Training performance graph
# -------------------------

plt.figure()

plt.plot(
    range(1, EPOCHS + 1),
    train_accuracies,
    label="Training"
)

plt.plot(
    range(1, EPOCHS + 1),
    val_accuracies,
    label="Validation"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Training Performance")
plt.legend()

plt.savefig(
    RESULTS_DIR / "training_accuracy.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print(
    "Training graph saved to "
    "results/training_accuracy.png"
)