"""
Classify cell images into cell-cycle phases.

Input: a folder of BBBC048-style single-cell images, two per cell:
    <cell_id>_Ch3.ome.jpg   (brightfield)
    <cell_id>_Ch6.ome.jpg   (darkfield)
Subfolders are searched too. Cells missing either image are skipped.

Each cell is scored by all 5 models of the ensemble, in all 8 orientations
(test-time augmentation), and the class probabilities are averaged.

Output: a CSV with one row per cell: id, predicted phase, confidence,
and the probability of every phase.

Usage:
    python src/predict.py path/to/images                 # writes predictions.csv
    python src/predict.py path/to/images --out my.csv
    python src/predict.py path/to/images --no-tta        # 8x faster, slightly less accurate
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_tta import eight_views  # noqa: E402
from train_cv import MODELS, get_device  # noqa: E402

DEFAULT_ENSEMBLE = Path("models/raw_bf_df/ensemble.pt")
BATCH_SIZE = 256


def find_cells(folder, channels):
    """Map cell id -> {channel: path}, keeping only cells with every channel."""
    cells = {}
    for channel in channels:
        for path in folder.rglob(f"*_{channel}.ome.jpg"):
            cell_id = str(path.relative_to(folder)).rsplit(f"_{channel}", 1)[0]
            cells.setdefault(cell_id, {})[channel] = path
    complete = {cell: paths for cell, paths in cells.items() if len(paths) == len(channels)}
    skipped = len(cells) - len(complete)
    if skipped:
        print(f"Skipping {skipped} cells with a missing channel image")
    return dict(sorted(complete.items()))


def load_cell(paths, channels, crop):
    """Stack the channel images into one (C, crop, crop) float tensor in 0-1."""
    layers = [np.array(Image.open(paths[c]).convert("L"), dtype=np.float32) / 255
              for c in channels]
    image = torch.from_numpy(np.stack(layers))
    height, width = image.shape[-2:]
    if height < crop or width < crop:
        raise ValueError(f"{paths[channels[0]]}: image is {height}x{width}, need at least {crop}x{crop}")
    top, left = (height - crop) // 2, (width - crop) // 2
    return image[:, top:top + crop, left:left + crop]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--ensemble", type=Path, default=DEFAULT_ENSEMBLE)
    parser.add_argument("--no-tta", action="store_true",
                        help="skip the 8-orientation averaging")
    args = parser.parse_args()

    if not args.ensemble.exists():
        raise SystemExit(f"{args.ensemble} not found. Create it with:\n"
                         "  python src/export_ensemble.py --run-name raw_bf_df")

    bundle = torch.load(args.ensemble, map_location="cpu")
    channels, class_names, crop = bundle["channels"], bundle["class_names"], bundle["crop"]
    device = get_device()

    models = []
    for member in bundle["members"]:
        model = MODELS[bundle["model"]](len(class_names), len(channels))
        model.load_state_dict(member["state_dict"])
        model.to(device).eval()
        mean = torch.tensor(member["mean"], device=device).view(1, -1, 1, 1)
        std = torch.tensor(member["std"], device=device).view(1, -1, 1, 1)
        models.append((model, mean, std))

    cells = find_cells(args.images_dir, channels)
    if not cells:
        raise SystemExit(f"No cells found in {args.images_dir} "
                         f"(expected files like 123_{channels[0]}.ome.jpg)")
    print(f"Classifying {len(cells)} cells with {len(models)} models"
          + ("" if args.no_tta else " x 8 orientations"))

    cell_ids = list(cells)
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(cell_ids), BATCH_SIZE):
            batch_ids = cell_ids[start:start + BATCH_SIZE]
            batch = torch.stack([load_cell(cells[c], channels, crop) for c in batch_ids]).to(device)
            views = [batch] if args.no_tta else list(eight_views(batch))
            total = torch.zeros(len(batch_ids), len(class_names), device=device)
            for model, mean, std in models:
                for view in views:
                    total += torch.softmax(model((view - mean) / std), dim=1)
            probabilities.append((total / (len(models) * len(views))).cpu().numpy())
    probabilities = np.concatenate(probabilities)

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cell_id", "predicted_phase", "confidence"]
                        + [f"p_{name}" for name in class_names])
        for cell_id, probs in zip(cell_ids, probabilities):
            best = int(probs.argmax())
            writer.writerow([cell_id, class_names[best], f"{probs[best]:.4f}"]
                            + [f"{p:.4f}" for p in probs])

    counts = np.bincount(probabilities.argmax(1), minlength=len(class_names))
    print("Predicted phases: " + ", ".join(f"{n} {c}" for n, c in zip(class_names, counts) if c))
    print(f"Saved predictions to {args.out}")


if __name__ == "__main__":
    main()
