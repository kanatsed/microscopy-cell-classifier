"""
Per-class threshold tuning for a finished cross-validation run. No retraining.

The model outputs a score for each class and predicts the highest one.
Here we learn one small "nudge" per class, added to its score before
picking the highest. A positive nudge makes the model say that class
more readily; a negative nudge, less readily. The nudges are chosen to
maximize macro-F1.

Keeping the test score honest:
- Nudges are tuned only on validation images, never on test images.
- For each test fold, we pool the validation images of all 5 fold models
  (each scored by its own model), but drop every image that belongs to
  that test fold. Pooling gives more rare-class examples to tune on than
  one small validation set.

Usage:
    python src/tune_thresholds.py --run-name long_bn_dihedral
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
    build_transforms, get_device, load_images, make_loader, num_input_channels,
    save_confusion_matrices,
)

BIAS_GRID = np.arange(-4.0, 4.01, 0.25)
PASSES = 3


def fast_macro_f1(targets, predictions, num_classes):
    """Same result as sklearn's macro-F1, but fast enough to call thousands of times."""
    confusion = np.bincount(targets * num_classes + predictions,
                            minlength=num_classes ** 2).reshape(num_classes, num_classes)
    true_positives = np.diag(confusion)
    predicted = confusion.sum(axis=0)
    actual = confusion.sum(axis=1)
    denominator = predicted + actual
    f1 = np.where(denominator > 0, 2 * true_positives / np.maximum(denominator, 1), 0.0)
    return f1.mean()


def tune_biases(log_probs, targets, num_classes):
    """Find one additive bias per class that maximizes macro-F1 (coordinate search).

    Go through the classes one at a time, try every bias on the grid for that
    class while keeping the others fixed, keep the best, and repeat a few
    passes. Ties go to the bias closest to 0, i.e. the smallest change.
    """
    biases = np.zeros(num_classes)
    for _ in range(PASSES):
        for c in range(num_classes):
            best_score, best_bias = -1.0, biases[c]
            for bias in sorted(BIAS_GRID, key=abs):
                trial = biases.copy()
                trial[c] = bias
                score = fast_macro_f1(targets, (log_probs + trial).argmax(1), num_classes)
                if score > best_score + 1e-12:
                    best_score, best_bias = score, bias
            biases[c] = best_bias
    return biases


def score_images(model, images, labels, indices, transform, device):
    """Log-probabilities of every class for the given images."""
    loader = make_loader(images, labels, indices, transform)
    model.eval()
    outputs = []
    with torch.no_grad():
        for batch, _ in loader:
            outputs.append(torch.log_softmax(model(batch.to(device)), dim=1).cpu().numpy())
    return np.concatenate(outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True,
                        help="a finished train_cv.py run, e.g. long_bn_dihedral")
    args = parser.parse_args()

    run_results = RESULTS_ROOT / args.run_name
    summary = json.loads((run_results / "summary.json").read_text())
    out_dir = run_results / "thresholds"
    out_dir.mkdir(exist_ok=True)

    device = get_device()
    print("Loading images into memory...")
    input_mode = summary.get("input", "merged")  # older runs predate --input
    images, labels, class_names = load_images(DATA_DIR, input_mode)
    num_classes = len(class_names)

    # Rebuild exactly the same splits as train_cv.py
    splitter = StratifiedKFold(n_splits=summary["folds"], shuffle=True,
                               random_state=RANDOM_SEED)
    folds = []
    for dev_idx, test_idx in splitter.split(labels, labels):
        train_idx, val_idx = train_test_split(dev_idx, test_size=VAL_FRACTION,
                                              stratify=labels[dev_idx],
                                              random_state=RANDOM_SEED)
        folds.append((train_idx, val_idx, test_idx))

    # Score each fold's validation and test images with that fold's model
    val_scores, test_scores = [], []
    for fold, (train_idx, val_idx, test_idx) in enumerate(folds, start=1):
        _, eval_transform = build_transforms(input_mode, summary["augment"], images, train_idx)
        model = MODELS[summary["model"]](num_classes, num_input_channels(input_mode)).to(device)
        model.load_state_dict(torch.load(MODEL_ROOT / args.run_name / f"fold{fold}.pth",
                                         map_location=device))
        val_scores.append(score_images(model, images, labels, val_idx, eval_transform, device))
        test_scores.append(score_images(model, images, labels, test_idx, eval_transform, device))
        print(f"Scored fold {fold}")

    fold_rows = []
    all_test_idx, before_predictions, after_predictions = [], [], []

    for fold, (_, _, test_idx) in enumerate(folds, start=1):
        # Pool validation scores from every fold model, minus this fold's test images
        test_set = set(test_idx.tolist())
        pooled_scores, pooled_targets = [], []
        for (_, val_idx, _), scores in zip(folds, val_scores):
            keep = np.array([i not in test_set for i in val_idx])
            pooled_scores.append(scores[keep])
            pooled_targets.append(labels[val_idx][keep])
        pooled_scores = np.concatenate(pooled_scores)
        pooled_targets = np.concatenate(pooled_targets)

        biases = tune_biases(pooled_scores, pooled_targets, num_classes)

        scores = test_scores[fold - 1]
        targets = labels[test_idx]
        before = scores.argmax(1)
        after = (scores + biases).argmax(1)

        row = {
            "fold": fold,
            "tuning_images": int(len(pooled_targets)),
            "biases": dict(zip(class_names, map(float, biases))),
            "test_macro_f1_before": float(fast_macro_f1(targets, before, num_classes)),
            "test_macro_f1_after": float(fast_macro_f1(targets, after, num_classes)),
            "test_accuracy_before": float(accuracy_score(targets, before)),
            "test_accuracy_after": float(accuracy_score(targets, after)),
        }
        fold_rows.append(row)
        all_test_idx.append(test_idx)
        before_predictions.append(before)
        after_predictions.append(after)

        print(f"Fold {fold} | macro-F1 {row['test_macro_f1_before']:.4f} -> "
              f"{row['test_macro_f1_after']:.4f} | biases "
              + " ".join(f"{n[:4]}={b:+.2f}" for n, b in zip(class_names, biases)))

    all_test_idx = np.concatenate(all_test_idx)
    targets = labels[all_test_idx]
    before = np.concatenate(before_predictions)
    after = np.concatenate(after_predictions)

    def mean_std(key):
        values = np.array([r[key] for r in fold_rows])
        return float(values.mean()), float(values.std())

    per_class = lambda p: dict(zip(class_names, map(float, f1_score(
        targets, p, labels=list(range(num_classes)), average=None, zero_division=0))))

    result = {
        "run_name": args.run_name,
        "macro_f1_before": mean_std("test_macro_f1_before"),
        "macro_f1_after": mean_std("test_macro_f1_after"),
        "accuracy_before": mean_std("test_accuracy_before"),
        "accuracy_after": mean_std("test_accuracy_after"),
        "pooled_macro_f1_before": float(fast_macro_f1(targets, before, num_classes)),
        "pooled_macro_f1_after": float(fast_macro_f1(targets, after, num_classes)),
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
    print(f"Macro-F1 ({len(folds)}-fold): {b[0]:.4f} ± {b[1]:.4f}  ->  {a[0]:.4f} ± {a[1]:.4f}")
    b, a = result["accuracy_before"], result["accuracy_after"]
    print(f"Accuracy ({len(folds)}-fold): {b[0]:.4f} ± {b[1]:.4f}  ->  {a[0]:.4f} ± {a[1]:.4f}")
    print("\nPer-class F1 (pooled):")
    for name in class_names:
        print(f"  {name:10s} {result['per_class_f1_before'][name]:.2f} -> "
              f"{result['per_class_f1_after'][name]:.2f}")
    print(f"\nResults saved to {out_dir}/")


if __name__ == "__main__":
    main()
