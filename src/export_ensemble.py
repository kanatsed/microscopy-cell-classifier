"""
Pack the 5 fold models of a finished run into one self-contained file.

The file holds each model's weights plus the brightness normalization it
was trained with, so predict.py works without the training data.

Usage:
    python src/export_ensemble.py --run-name raw_bf_df
    -> models/raw_bf_df/ensemble.pt
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from train_cv import (  # noqa: E402
    DATA_DIR, MODEL_ROOT, RANDOM_SEED, RAW_CHANNELS, RESULTS_ROOT, VAL_FRACTION,
    channel_stats, load_images,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()

    summary = json.loads((RESULTS_ROOT / args.run_name / "summary.json").read_text())
    if summary.get("input", "merged") != "bf_df":
        raise SystemExit("Only runs trained on raw brightfield + darkfield (--input bf_df) can be exported.")

    print("Loading images to recompute each fold's normalization...")
    images, labels, class_names = load_images(DATA_DIR, "bf_df")

    splitter = StratifiedKFold(n_splits=summary["folds"], shuffle=True,
                               random_state=RANDOM_SEED)
    members = []
    for fold, (dev_idx, _) in enumerate(splitter.split(labels, labels), start=1):
        train_idx, _ = train_test_split(dev_idx, test_size=VAL_FRACTION,
                                        stratify=labels[dev_idx],
                                        random_state=RANDOM_SEED)
        mean, std = channel_stats(images, train_idx)
        state = torch.load(MODEL_ROOT / args.run_name / f"fold{fold}.pth", map_location="cpu")
        members.append({"state_dict": state, "mean": mean, "std": std})
        print(f"Fold {fold}: mean {mean}, std {std}")

    bundle = {
        "run_name": args.run_name,
        "model": summary["model"],
        "channels": RAW_CHANNELS,
        "class_names": class_names,
        "crop": 64,
        "cv_macro_f1": [summary["macro_f1_mean"], summary["macro_f1_std"]],
        "members": members,
    }
    out_path = MODEL_ROOT / args.run_name / "ensemble.pt"
    torch.save(bundle, out_path)
    print(f"Saved {len(members)}-model ensemble to {out_path}")


if __name__ == "__main__":
    main()
