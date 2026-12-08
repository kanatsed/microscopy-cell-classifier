"""
5-fold cross-validated training for BBBC048 cell-cycle classification.

How the evaluation works:
- All images are split into 5 equal parts ("folds"), each with the same
  class mix. Each fold takes one turn as the test set, so every image,
  including all 15 Anaphase cells, is tested exactly once.
- Inside each turn, the other 4 folds are split again into train (85%)
  and validation (15%). Validation picks the best epoch; test is never
  used for any decision.
- The best epoch is chosen by validation macro-F1, not accuracy.

The final report gives macro-F1 as mean ± std over the 5 folds, plus a
"pooled" score computed from all out-of-fold predictions together.

Usage:
    python src/train_cv.py --run-name my_run    # full run with the current best settings
    python src/train_cv.py --run-name x --model baseline --augment baseline --epochs 10 --scheduler none --patience 0 --sampler balanced   # original baseline
    python src/train_cv.py --run-name smoke --max-batches 3 --epochs 1   # quick smoke test
    python src/train_cv.py --run-name x --input bf_df   # raw brightfield + darkfield input
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files, never open windows
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, transforms


# -------------------------
# Configuration
# -------------------------

DATA_DIR = Path("data/merged/CellCycle")
# Raw single-channel images extracted from data/raw/BBBC048v1/CellCycle.zip.
# Ch3 = brightfield, Ch6 = darkfield. Ch4 (fluorescence, the DNA stain used
# to create the G1/S/G2 labels) is deliberately NOT used: feeding it to the
# model would leak the answer. Same choice as Eulenberg et al. 2017.
CHANNEL_DIR = Path("data/channels/CellCycle")
RAW_CHANNELS = ["Ch3", "Ch6"]
MODEL_ROOT = Path("models")
RESULTS_ROOT = Path("results/cv")

BATCH_SIZE = 64
LEARNING_RATE = 0.001
VAL_FRACTION = 0.15
RANDOM_SEED = 42


# -------------------------
# Image preprocessing
# -------------------------

NORMALIZE = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])


class RandomRotate90:
    """Rotate by 0, 90, 180 or 270 degrees. Lossless: no stretching, no black corners."""

    ROTATIONS = [None, Image.Transpose.ROTATE_90,
                 Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270]

    def __call__(self, image):
        turns = torch.randint(4, (1,)).item()
        if isinstance(image, torch.Tensor):  # raw-channel input is a tensor
            return torch.rot90(image, turns, dims=(-2, -1))
        rotation = self.ROTATIONS[turns]
        return image if rotation is None else image.transpose(rotation)


# "baseline": the original recipe (resize to 64, flips, small random tilt).
# "dihedral": crop the 66px image to 64px instead of squashing it, plus flips
#             and 90-degree turns. Cells have no "up", so all 8 orientations
#             are equally valid and nothing gets distorted.
AUGMENTATIONS = {
    "baseline": (
        transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            NORMALIZE,
        ]),
        transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            NORMALIZE,
        ]),
    ),
    "dihedral": (
        transforms.Compose([
            transforms.CenterCrop(64),
            transforms.RandomHorizontalFlip(),
            RandomRotate90(),
            transforms.ToTensor(),
            NORMALIZE,
        ]),
        transforms.Compose([
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            NORMALIZE,
        ]),
    ),
}


def channel_stats(images, indices):
    """Average brightness and spread of each channel (0-1 scale), over the given images."""
    stack = np.stack([images[i] for i in indices])  # (N, H, W, C), uint8
    mean = [float(stack[..., c].mean() / 255) for c in range(stack.shape[-1])]
    std = [float(stack[..., c].std() / 255) for c in range(stack.shape[-1])]
    return mean, std


def build_transforms(input_mode, augment, images, train_idx):
    """(train transform, eval transform) for one fold."""
    if input_mode == "merged":
        return AUGMENTATIONS[augment]
    if augment != "dihedral":
        raise ValueError("raw-channel input only supports --augment dihedral")
    # Normalize with this fold's training images only, so test images
    # never influence anything.
    mean, std = channel_stats(images, train_idx)
    normalize = transforms.Normalize(mean=mean, std=std)
    train = transforms.Compose([
        transforms.ToTensor(),  # (H, W, C) uint8 -> (C, H, W) float in 0-1
        transforms.CenterCrop(64),
        transforms.RandomHorizontalFlip(),
        RandomRotate90(),
        normalize,
    ])
    evaluate = transforms.Compose([
        transforms.ToTensor(),
        transforms.CenterCrop(64),
        normalize,
    ])
    return train, evaluate


# -------------------------
# Models
# -------------------------

class CellCycleCNN(nn.Module):
    """The original baseline model: 3 conv layers, ~95k parameters."""

    def __init__(self, num_classes, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def conv_block(in_channels, out_channels):
    """Two 3x3 convolutions, each followed by BatchNorm, then halve the size.

    BatchNorm keeps the numbers flowing through the network in a stable
    range, which makes training faster and less jumpy.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CellCycleCNNv2(nn.Module):
    """Deeper model with BatchNorm: 4 blocks (64 -> 32 -> 16 -> 8 -> 4 px), ~1.2M parameters."""

    def __init__(self, num_classes, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(in_channels, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


MODELS = {"baseline": CellCycleCNN, "bn": CellCycleCNNv2}


# -------------------------
# Helpers
# -------------------------

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    print("WARNING: MPS not available, falling back to CPU")
    return torch.device("cpu")


# How strongly the sampler boosts rare classes. Each image is drawn with
# weight 1 / (class count ** power):
#   balanced (power 1)   -> every class drawn equally often (the baseline)
#   sqrt     (power 0.5) -> rare classes boosted, but much less extremely
#   natural  (power 0)   -> no boosting; classes appear as often as in the data
SAMPLER_POWERS = {"balanced": 1.0, "sqrt": 0.5, "natural": 0.0}


def make_sampler(train_labels, num_classes, mode):
    class_counts = np.bincount(train_labels, minlength=num_classes)
    sample_weights = 1.0 / class_counts[train_labels] ** SAMPLER_POWERS[mode]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_labels),
        replacement=True,
    )


def load_images(data_dir, input_mode="merged"):
    """Read every image from disk once and keep it in memory (~300-420 MB).

    This avoids re-reading JPEGs every epoch and lets us skip DataLoader
    worker processes, which hung on macOS.

    input_mode "merged": the RGB merged JPEGs (PIL images).
    input_mode "bf_df":  brightfield + darkfield stacked into one
                         (66, 66, 2) uint8 array per cell.
    Both modes list cells in the same order, so the folds are identical.
    """
    folder = datasets.ImageFolder(data_dir)
    images = []
    for path, _ in folder.samples:
        if input_mode == "merged":
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        else:
            path = Path(path)
            cell_id = path.name.split("_")[0]
            channels = []
            for channel in RAW_CHANNELS:
                channel_path = CHANNEL_DIR / path.parent.name / f"{cell_id}_{channel}.ome.jpg"
                with Image.open(channel_path) as image:
                    channels.append(np.array(image.convert("L")))
            images.append(np.stack(channels, axis=-1))
    return images, np.array(folder.targets), folder.classes


def num_input_channels(input_mode):
    return 3 if input_mode == "merged" else len(RAW_CHANNELS)


class InMemoryDataset(Dataset):
    """Some of the cached images, with a transform applied on each access."""

    def __init__(self, images, labels, indices, transform):
        self.images = images
        self.labels = labels
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        return self.transform(self.images[index]), int(self.labels[index])


def make_loader(images, labels, indices, transform, sampler=None, max_batches=None):
    loader = DataLoader(
        InMemoryDataset(images, labels, indices, transform),
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle=False,
        num_workers=0,  # load in the main process; images are already in memory
    )
    loader.max_batches = max_batches
    return loader


def iterate(loader):
    """Yield batches, stopping early if --max-batches was given."""
    for i, batch in enumerate(loader):
        if loader.max_batches is not None and i >= loader.max_batches:
            break
        yield batch


def predict(model, loader, device):
    """Return (true labels, predicted labels) for a whole loader."""
    model.eval()
    all_targets, all_predictions = [], []
    with torch.no_grad():
        for images, targets in iterate(loader):
            outputs = model(images.to(device))
            all_predictions.append(outputs.argmax(dim=1).cpu().numpy())
            all_targets.append(targets.numpy())
    return np.concatenate(all_targets), np.concatenate(all_predictions)


def macro_f1(targets, predictions, num_classes):
    # labels=... makes every class count, even if absent from a small batch
    return f1_score(
        targets, predictions,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0,
    )


# -------------------------
# Train and evaluate one fold
# -------------------------

def run_fold(fold, train_idx, val_idx, test_idx, images, labels, num_classes,
             device, args, model_dir):

    torch.manual_seed(RANDOM_SEED + fold)

    train_transform, eval_transform = build_transforms(args.input, args.augment, images, train_idx)

    train_loader = make_loader(
        images, labels, train_idx, train_transform,
        sampler=make_sampler(labels[train_idx], num_classes, args.sampler),
        max_batches=args.max_batches,
    )
    val_loader = make_loader(images, labels, val_idx, eval_transform,
                             max_batches=args.max_batches)
    test_loader = make_loader(images, labels, test_idx, eval_transform,
                              max_batches=args.max_batches)

    model = MODELS[args.model](num_classes, num_input_channels(args.input)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Cosine schedule: the learning rate starts at LEARNING_RATE and smoothly
    # shrinks towards 0 by the last epoch, so late epochs make fine adjustments.
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
                 if args.scheduler == "cosine" else None)

    checkpoint_path = model_dir / f"fold{fold}.pth"
    best_val_f1 = -1.0  # -1 so the first epoch is always saved
    epochs_since_best = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, num_batches = 0.0, 0
        for images, targets in iterate(train_loader):
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            num_batches += 1

        if scheduler is not None:
            scheduler.step()

        val_targets, val_predictions = predict(model, val_loader, device)
        val_f1 = macro_f1(val_targets, val_predictions, num_classes)
        val_acc = accuracy_score(val_targets, val_predictions)

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            epochs_since_best = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_since_best += 1

        history.append({
            "epoch": epoch,
            "train_loss": running_loss / max(num_batches, 1),
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
        })
        print(
            f"  Fold {fold} | Epoch {epoch}/{args.epochs} | "
            f"Loss {history[-1]['train_loss']:.4f} | "
            f"Val acc {val_acc:.4f} | Val macro-F1 {val_f1:.4f}"
            + ("  <- best" if is_best else "")
        )

        # Early stopping: give up if validation macro-F1 hasn't improved
        # for `patience` epochs in a row. Saves time; the best epoch is kept.
        if args.patience and epochs_since_best >= args.patience:
            print(f"  Fold {fold} | Stopping early: no improvement for {args.patience} epochs")
            break

    # Test the best epoch on this fold's test images
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_targets, test_predictions = predict(model, test_loader, device)
    tested_idx = test_idx[: len(test_targets)]  # shorter only in smoke tests

    return {
        "fold": fold,
        "best_epoch": max(history, key=lambda h: h["val_macro_f1"])["epoch"],
        "test_accuracy": accuracy_score(test_targets, test_predictions),
        "test_macro_f1": macro_f1(test_targets, test_predictions, num_classes),
        "history": history,
    }, tested_idx, test_predictions


# -------------------------
# Plots
# -------------------------

def save_confusion_matrices(targets, predictions, class_names, out_dir):
    for normalize, name, fmt in [(None, "counts", "d"), ("true", "normalized", ".2f")]:
        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay.from_predictions(
            targets, predictions,
            labels=list(range(len(class_names))),
            display_labels=class_names,
            normalize=normalize,
            values_format=fmt,
            xticks_rotation=45,
            ax=ax,
        )
        title = "row-normalized (recall)" if normalize else "counts"
        ax.set_title(f"All folds pooled - {title}")
        fig.tight_layout()
        fig.savefig(out_dir / f"confusion_matrix_{name}.png", dpi=200)
        plt.close(fig)


def save_curves(fold_results, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for result in fold_results:
        epochs = [h["epoch"] for h in result["history"]]
        axes[0].plot(epochs, [h["val_macro_f1"] for h in result["history"]],
                     label=f"Fold {result['fold']}")
        axes[1].plot(epochs, [h["train_loss"] for h in result["history"]],
                     label=f"Fold {result['fold']}")
    axes[0].set(title="Validation macro-F1", xlabel="Epoch", ylabel="Macro-F1")
    axes[1].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=200)
    plt.close(fig)


# -------------------------
# Main
# -------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True,
                        help="results go to results/cv/<run-name>/; pick a new name per experiment")
    parser.add_argument("--sampler", choices=list(SAMPLER_POWERS), default="sqrt")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--scheduler", choices=["none", "cosine"], default="cosine")
    parser.add_argument("--patience", type=int, default=10,
                        help="stop after this many epochs without improvement (0 = never)")
    parser.add_argument("--model", choices=list(MODELS), default="bn")
    parser.add_argument("--augment", choices=list(AUGMENTATIONS), default="dihedral")
    parser.add_argument("--input", choices=["merged", "bf_df"], default="bf_df",
                        help="merged RGB JPEGs, or raw brightfield + darkfield channels")
    parser.add_argument("--max-batches", type=int, default=None,
                        help="limit batches per pass, for quick smoke tests only")
    args = parser.parse_args()

    np.random.seed(RANDOM_SEED)
    device = get_device()

    model_dir = MODEL_ROOT / args.run_name
    results_dir = RESULTS_ROOT / args.run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading images into memory...")
    images, labels, class_names = load_images(DATA_DIR, args.input)
    num_classes = len(class_names)

    print(f"Device: {device} | Images: {len(labels)} | Run: {args.run_name} | Input: {args.input} | "
          f"Sampler: {args.sampler} | "
          f"Model: {args.model} | Augment: {args.augment} | "
          f"Epochs: {args.epochs} | Scheduler: {args.scheduler} | Patience: {args.patience}")
    for i, name in enumerate(class_names):
        print(f"  {name}: {np.sum(labels == i)}")

    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True,
                               random_state=RANDOM_SEED)

    fold_results = []
    oof_indices, oof_predictions = [], []
    start = time.time()

    for fold, (dev_idx, test_idx) in enumerate(splitter.split(labels, labels), start=1):
        train_idx, val_idx = train_test_split(
            dev_idx,
            test_size=VAL_FRACTION,
            stratify=labels[dev_idx],
            random_state=RANDOM_SEED,
        )
        print(f"\nFold {fold}/{args.folds}: "
              f"train {len(train_idx)}, val {len(val_idx)}, test {len(test_idx)}")

        result, tested_idx, predictions = run_fold(
            fold, train_idx, val_idx, test_idx, images, labels, num_classes,
            device, args, model_dir,
        )
        fold_results.append(result)
        oof_indices.append(tested_idx)
        oof_predictions.append(predictions)
        print(f"  Fold {fold} TEST | acc {result['test_accuracy']:.4f} | "
              f"macro-F1 {result['test_macro_f1']:.4f} "
              f"(best epoch {result['best_epoch']})")

    # -------------------------
    # Summary over all folds
    # -------------------------

    oof_indices = np.concatenate(oof_indices)
    oof_predictions = np.concatenate(oof_predictions)
    oof_targets = labels[oof_indices]

    fold_f1s = np.array([r["test_macro_f1"] for r in fold_results])
    fold_accs = np.array([r["test_accuracy"] for r in fold_results])
    per_class_f1 = f1_score(oof_targets, oof_predictions,
                            labels=list(range(num_classes)),
                            average=None, zero_division=0)

    summary = {
        "run_name": args.run_name,
        "folds": args.folds,
        "epochs": args.epochs,
        "sampler": args.sampler,
        "scheduler": args.scheduler,
        "patience": args.patience,
        "model": args.model,
        "augment": args.augment,
        "input": args.input,
        "macro_f1_mean": float(fold_f1s.mean()),
        "macro_f1_std": float(fold_f1s.std()),
        "accuracy_mean": float(fold_accs.mean()),
        "accuracy_std": float(fold_accs.std()),
        "pooled_macro_f1": float(macro_f1(oof_targets, oof_predictions, num_classes)),
        "pooled_accuracy": float(accuracy_score(oof_targets, oof_predictions)),
        "per_class_f1": dict(zip(class_names, map(float, per_class_f1))),
        "minutes": round((time.time() - start) / 60, 1),
        "fold_results": fold_results,
    }

    report = classification_report(
        oof_targets, oof_predictions,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0,
    )

    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (results_dir / "classification_report.txt").write_text(report)
    np.savetxt(
        results_dir / "oof_predictions.csv",
        np.column_stack([oof_indices, oof_targets, oof_predictions]),
        fmt="%d", delimiter=",", header="image_index,true_label,predicted_label",
        comments="",
    )
    save_confusion_matrices(oof_targets, oof_predictions, class_names, results_dir)
    save_curves(fold_results, results_dir)

    print("\n" + "=" * 60)
    print(f"Run: {args.run_name}  ({summary['minutes']} min)")
    print(f"Macro-F1  ({args.folds}-fold): {summary['macro_f1_mean']:.4f} ± {summary['macro_f1_std']:.4f}")
    print(f"Accuracy  ({args.folds}-fold): {summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f}")
    print(f"Pooled macro-F1 (all {len(oof_targets)} images): {summary['pooled_macro_f1']:.4f}")
    print("\nPooled per-class report:\n")
    print(report)
    print(f"Results saved to {results_dir}/")


if __name__ == "__main__":
    main()
