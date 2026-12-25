#!/usr/bin/env python3
"""Plot FT-10 training histories. Run from anywhere:
python scripts/plot_training_history.py
Dependencies: pip install pandas matplotlib
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
HISTORY_DIR = ROOT / "results" / "training_ft10"
OUT_DIR = HISTORY_DIR / "plots"
FOLDS = range(1, 6)
REQUIRED = {"epoch", "accuracy", "loss", "val_accuracy", "val_loss"}


def load_histories():
    histories = {}
    for fold in FOLDS:
        path = HISTORY_DIR / f"training_history_fold_{fold}.csv"
        if not path.is_file():
            raise FileNotFoundError(
                f"CSV Fold {fold} tidak ditemukan: {path}\n"
                "Pastikan kelima CSV berada di results/training_ft10/."
            )
        df = pd.read_csv(path)
        missing = REQUIRED - set(df.columns)
        if missing:
            raise ValueError(f"Kolom hilang di {path.name}: {sorted(missing)}")
        for col in REQUIRED:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[list(REQUIRED)].isna().any().any():
            raise ValueError(f"Ada nilai kosong/non-numerik di {path.name}.")
        histories[fold] = df.sort_values("epoch").reset_index(drop=True)
    return histories


def plot_folds(histories, metric, val_metric, label, filename):
    fig = plt.figure(figsize=(10, 10.5))
    gs = fig.add_gridspec(3, 4)
    positions = [
        gs[0, 0:2],
        gs[0, 2:4],
        gs[1, 0:2],
        gs[1, 2:4],
        gs[2, 1:3],
    ]
    axes = [fig.add_subplot(pos) for pos in positions]
    for fold, ax in zip(FOLDS, axes):
        df = histories[fold]
        ax.plot(df.epoch, df[metric], marker="o", markersize=3,
                linewidth=1.8, label=f"Training {label}")
        ax.plot(df.epoch, df[val_metric], marker="o", markersize=3,
                linewidth=1.8, label=f"Validation {label}")
        ax.set_title(f"Fold {fold} ({len(df)} epoch)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle(f"Training and Validation {label} - DenseNet121 FT-10")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path = OUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_mean(histories, metric, val_metric, label, filename):
    # Mean per epoch memakai fold yang memang memiliki epoch tersebut.
    rows = []
    for fold, df in histories.items():
        for _, row in df.iterrows():
            rows.append({
                "fold": fold, "epoch": int(row.epoch),
                "training": float(row[metric]),
                "validation": float(row[val_metric])
            })
    long_df = pd.DataFrame(rows)
    summary = long_df.groupby("epoch").agg(
        training_mean=("training", "mean"),
        validation_mean=("validation", "mean"),
        n_folds=("fold", "nunique")
    ).reset_index()

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(summary.epoch, summary.training_mean, marker="o",
            label=f"Mean Training {label}")
    ax.plot(summary.epoch, summary.validation_mean, marker="o",
            label=f"Mean Validation {label}")
    ax.set_title(f"Mean Training and Validation {label} - DenseNet121 FT-10")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(label)
    ax.grid(True, alpha=0.3)
    ax.legend()
    note = "Fold yang berkontribusi per epoch: " + ", ".join(
        f"{int(r.epoch)}={int(r.n_folds)}" for r in summary.itertuples()
    )
    fig.text(0.5, 0.01, note, ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.05, 1, 1])

    path = OUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    summary.to_csv(OUT_DIR / filename.replace(".png", "_data.csv"), index=False)
    return path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    histories = load_histories()
    print("Jumlah epoch:")
    for fold, df in histories.items():
        print(f"  Fold {fold}: {len(df)}")

    outputs = [
        plot_folds(histories, "accuracy", "val_accuracy",
                   "Accuracy", "accuracy_per_fold.png"),
        plot_folds(histories, "loss", "val_loss",
                   "Loss", "loss_per_fold.png"),
        plot_mean(histories, "accuracy", "val_accuracy",
                  "Accuracy", "accuracy_mean.png"),
        plot_mean(histories, "loss", "val_loss",
                  "Loss", "loss_mean.png"),
    ]
    print("\nGrafik berhasil dibuat:")
    for path in outputs:
        print(f"  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
