# Microscopy Cell-Cycle Classifier

A small CNN that classifies single Jurkat cells into seven cell-cycle phases (G1, S, G2, prophase, metaphase, anaphase and telophase). It uses only label-free **brightfield and darkfield** images, from the [BBBC048](https://bbbc.broadinstitute.org/BBBC048) imaging flow cytometry dataset.

The classes are very imbalanced: there are 14,333 G1 cells but only 15 in anaphase. The main metric is therefore **macro-F1**, which weighs every class equally. Accuracy is also reported, but a model can reach high accuracy while ignoring the rare phases entirely.

## Results

All numbers come from 5-fold stratified cross-validation, so every one of the 32,266 cells is tested exactly once. The ± values are the standard deviation across the 5 folds.

| Version | Macro-F1 | Accuracy |
|---|---|---|
| Baseline: small CNN, fully class-balanced sampling, 10 epochs | 0.33 ± 0.02 | 61% |
| + milder sampling (weight ∝ 1/√class size) | 0.42 ± 0.02 | 73% |
| + 40 epochs, cosine learning rate, early stopping | 0.50 ± 0.03 | 76% |
| + BatchNorm CNN, 8-orientation augmentation | 0.61 ± 0.04 | 79% |
| + raw brightfield/darkfield input (no fluorescence) | 0.64 ± 0.02 | 80% |
| + test-time augmentation | **0.65 ± 0.04** | **80.5%** |

For reference, the original paper reports 79.4% accuracy on the same seven classes from the same two channels ([Eulenberg et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5587733/)).

Per-class F1 for the final model, pooled over all cells:

| G1 | S | G2 | Prophase | Metaphase | Anaphase | Telophase |
|---|---|---|---|---|---|---|
| 0.88 | 0.67 | 0.83 | 0.67 | 0.23 | 0.30 | 1.00 |

Metaphase and anaphase remain hard. They have only 68 and 15 examples, and they are mostly confused with the neighbouring phases (prophase and G2).

Full reports, confusion matrices and training curves for each run are in [`results/cv/`](results/cv/).

## Important: no fluorescence input

The dataset includes a fluorescence channel (Ch4), the DNA stain from which the G1/S/G2 labels were derived. Giving it to the model would leak the answer, so only **Ch3 (brightfield) and Ch6 (darkfield)** are used. This is the same choice as the original paper. The merged RGB JPEGs shipped with the dataset contain some Ch4 signal, so they are not used for the final model.

## Setup

Requires Python 3.12. Training was done on Apple Silicon using MPS; it also runs on CPU, just slowly.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Data

Download `CellCycle.zip` from the [BBBC048 page](https://bbbc.broadinstitute.org/BBBC048) into `data/raw/BBBC048v1/`, then extract:

```bash
# Brightfield + darkfield images (the model's input)
unzip -q data/raw/BBBC048v1/CellCycle.zip 'CellCycle/*/*_Ch3.ome.jpg' 'CellCycle/*/*_Ch6.ome.jpg' -d data/channels

# Merged images (used to list cells and labels, and for the older experiments)
unzip -q data/raw/BBBC048v1/CellCycle.zip 'CellCycle/*/*_merged.jpg' -d data/merged
```

The folder layout is `data/<channels|merged>/CellCycle/<phase>/<cell_id>_<channel>.jpg`. The `data/` and `models/` folders are excluded from git.

## Usage

**Train and evaluate** with 5-fold cross-validation (about 1.5 hours on an M-series Mac):

```bash
python src/train_cv.py --run-name raw_bf_df
```

The defaults are the best settings found. Every setting can be changed (`--input`, `--sampler`, `--model`, `--augment`, `--epochs` and others; see `--help`). Results go to `results/cv/<run-name>/` and models to `models/<run-name>/`.

**Evaluate a finished run with test-time augmentation**, or try per-class threshold tuning (this one did not help):

```bash
python src/evaluate_tta.py --run-name raw_bf_df
python src/tune_thresholds.py --run-name raw_bf_df
```

**Predict new cells.** First pack the 5 fold models into one file, then point the predictor at a folder of `<id>_Ch3.ome.jpg` and `<id>_Ch6.ome.jpg` pairs:

```bash
python src/export_ensemble.py --run-name raw_bf_df     # -> models/raw_bf_df/ensemble.pt
python src/predict.py path/to/images --out predictions.csv
```

The predictor averages all 5 models over 8 orientations of each image. It writes one row per cell, with the predicted phase, its confidence, and the probability of every phase.

## Project layout

| File | Purpose |
|---|---|
| `src/train_cv.py` | Cross-validated training and evaluation (main script) |
| `src/evaluate_tta.py` | Test-time augmentation evaluation of a finished run |
| `src/tune_thresholds.py` | Per-class decision threshold tuning (kept for reference; no gain) |
| `src/export_ensemble.py` | Packs a run's fold models into one file for prediction |
| `src/predict.py` | Classifies new cell images |
| `src/train_baseline.py` | The original single-split baseline, kept for the record |
| `src/inspect_data.py` | Quick look at the raw data files |

## Limitations

- **Very few examples of the rare phases.** Metaphase has 68 examples and anaphase only 15, which caps what any model can learn from this data; per-class F1 for them is also noisy.
- **One dataset.** The model was trained and evaluated on one dataset of one cell line, from one instrument. It has not been tested on other cell types or microscopes.
- **No sample-level grouping in the split.** BBBC048 does not say which cells came from the same sample or acquisition run, so the split cannot keep those together.
