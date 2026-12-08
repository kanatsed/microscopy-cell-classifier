"""
Test-time augmentation (TTA) for a finished cross-validation run. No retraining.

Cells have no "up", so each test image is shown to its fold's model in all
8 orientations (4 rotations x flipped or not). The model's class
probabilities are averaged over the 8 views, and the highest average wins.
One odd-looking view then matters less.

Uses the exact same folds and saved models as train_cv.py, so the
"before" numbers must match that run's summary.

Usage:
    python src/evaluate_tta.py --run-name raw_bf_df
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from train_cv import (  # noqa: E402
    DATA_DIR, MODEL_ROOT, MODELS, RANDOM_SEED, RESULTS_ROOT, VAL_FRACTION,
    build_transforms, get_device, load_images, macro_f1, make_loader,
    num_input_channels, save_confusion_matrices,
)


def eight_views(batch):
    """All 8 orientations of a batch of images: 4 rotations, each also mirrored."""
    for flipped in (False, True):
        base = torch.flip(batch, dims=[-1]) if flipped else batch
        for turns in range(4):
            yield torch.rot90(base, turns, dims=(-2, -1))


def predict_probabilities(model, loader, device, tta):
    model.eval()
    outputs = []
    with torch.no_grad():
        for batch, _ in loader:
            batch = batch.to(device)
            if tta:
                probabilities = torch.stack(
                    [torch.softmax(model(view), dim=1) for view in eight_views(batch)]
                ).mean(dim=0)
            else:
                probabilities = torch.softmax(model(batch), dim=1)
            outputs.append(probabilities.cpu().numpy())
    return np.concatenate(outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True,
                        help="a finished train_cv.py run, e.g. raw_bf_df")
    args = parser.parse_args()

    run_results = RESULTS_ROOT / args.run_name
    summary = json.loads((run_results / "summary.json").read_text())
    out_dir = run_results / "tta"
    out_dir.mkdir(exist_ok=True)

    device = get_device()
    input_mode = summary.get("input", "merged")
    print("Loading images into memory...")
    images, labels, class_names = load_images(DATA_DIR, input_mode)
    num_classes = len(class_names)

    splitter = StratifiedKFold(n_splits=summary["folds"], shuffle=True,
                               random_state=RANDOM_SEED)

    fold_rows = []
    all_test_idx, before_predictions, after_predictions = [], [], []

    for fold, (dev_idx, test_idx) in enumerate(splitter.split(labels, labels), start=1):
        train_idx, _ = train_test_split(dev_idx, test_size=VAL_FRACTION,
                                        stratify=labels[dev_idx],
                                        random_state=RANDOM_SEED)
        _, eval_transform = build_transforms(input_mode, summary["augment"], images, train_idx)

        model = MODELS[summary["model"]](num_classes, num_input_channels(input_mode)).to(device)
        model.load_state_dict(torch.load(MODEL_ROOT / args.run_name / f"fold{fold}.pth",
                                         map_location=device))
        loader = make_loader(images, labels, test_idx, eval_transform)

        targets = labels[test_idx]
        before = predict_probabilities(model, loader, device, tta=False).argmax(1)
        after = predict_probabilities(model, loader, device, tta=True).argmax(1)

        row = {
            "fold": fold,
            "test_macro_f1_before": float(macro_f1(targets, before, num_classes)),
            "test_macro_f1_after": float(macro_f1(targets, after, num_classes)),
            "test_accuracy_before": float(accuracy_score(targets, before)),
            "test_accuracy_after": float(accuracy_score(targets, after)),
        }
        fold_rows.append(row)
        all_test_idx.append(test_idx)
        before_predictions.append(before)
        after_predictions.append(after)
        print(f"Fold {fold} | macro-F1 {row['test_macro_f1_before']:.4f} -> "
              f"{row['test_macro_f1_after']:.4f} | acc {row['test_accuracy_before']:.4f} -> "
              f"{row['test_accuracy_after']:.4f}")

    all_test_idx = np.concatenate(all_test_idx)
    targets = labels[all_test_idx]
    before = np.concatenate(before_predictions)
    after = np.concatenate(after_predictions)

    def mean_std(key):
        values = np.array([r[key] for r in fold_rows])
        return float(values.mean()), float(values.std())

    def per_class(predictions):
        scores = f1_score(targets, predictions, labels=list(range(num_classes)),
                          average=None, zero_division=0)
        return dict(zip(class_names, map(float, scores)))

    result = {
        "run_name": args.run_name,
        "macro_f1_before": mean_std("test_macro_f1_before"),
        "macro_f1_after": mean_std("test_macro_f1_after"),
        "accuracy_before": mean_std("test_accuracy_before"),
        "accuracy_after": mean_std("test_accuracy_after"),
        "pooled_macro_f1_before": float(macro_f1(targets, before, num_classes)),
        "pooled_macro_f1_after": float(macro_f1(targets, after, num_classes)),
        "per_class_f1_before": per_class(before),
        "per_class_f1_after": per_class(after),
        "folds": fold_rows,
    }
    report = classification_report(targets, after, labels=list(range(num_classes)),
                                   target_names=class_names, zero_division=0)

    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    (out_dir / "classification_report.txt").write_text(report)
    save_confusion_matrices(targets, after, class_names, out_dir)

    print("\n" + "=" * 60)
    b, a = result["macro_f1_before"], result["macro_f1_after"]
    print(f"Macro-F1 ({len(fold_rows)}-fold): {b[0]:.4f} ± {b[1]:.4f}  ->  {a[0]:.4f} ± {a[1]:.4f}")
    b, a = result["accuracy_before"], result["accuracy_after"]
    print(f"Accuracy ({len(fold_rows)}-fold): {b[0]:.4f} ± {b[1]:.4f}  ->  {a[0]:.4f} ± {a[1]:.4f}")
    print("\nPer-class F1 (pooled):")
    for name in class_names:
        print(f"  {name:10s} {result['per_class_f1_before'][name]:.2f} -> "
              f"{result['per_class_f1_after'][name]:.2f}")
    print(f"\nResults saved to {out_dir}/")


if __name__ == "__main__":
    main()
