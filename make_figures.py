"""Generate the figures used on the project website (docs/figures/).

Pulls from the saved artifacts (feature matrix, ensemble, spectrogram cache) so
the plots stay in sync with the pipeline. Run after step3/step4/step5_cnn.

    python make_figures.py
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

FIG_DIR = config.ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SHORT = ["Bach", "Beethoven", "Chopin", "Mozart"]

# Measured test results (from logs_step4_big.txt and logs_cnn_big.txt) on the
# scaled-up dataset: 338 recordings, full official test split (n=73 recordings).
# Kept here so the chart is reproducible without re-running every model.
SEG = {"SVM": 0.646, "RandForest": 0.626, "KNN": 0.516, "LogReg": 0.595,
       "GradBoost": 0.634, "Ensemble": 0.651, "CNN": 0.546}
REC = {"SVM": 0.836, "RandForest": 0.890, "KNN": 0.753, "LogReg": 0.767,
       "GradBoost": 0.877, "Ensemble": 0.849, "CNN": 0.740}
PROGRESS = [  # (label, best per-recording accuracy) — the iteration story
    ("Baseline\n40/comp, 310-d", 0.0),          # per-recording not measured then
    ("+balance+tune\n465-d, n=25 test", 0.800),
    ("+more data\n338 rec, n=73 test", 0.890),
]


def fig_model_comparison():
    models = list(SEG)
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.2, [SEG[m] for m in models], 0.4, label="per-segment",
           color="#4C72B0")
    ax.bar(x + 0.2, [REC[m] for m in models], 0.4, label="per-recording",
           color="#DD8452")
    ax.axhline(0.25, ls="--", c="grey", lw=1)
    ax.text(len(models) - 1, 0.265, "chance (4 classes)", color="grey", ha="right")
    ax.set_xticks(x); ax.set_xticklabels(models, rotation=20)
    ax.set_ylabel("test accuracy"); ax.set_ylim(0, 1)
    ax.set_title("Composer classification accuracy by model")
    for m, xi in zip(models, x):
        ax.text(xi + 0.2, REC[m] + 0.01, f"{REC[m]:.2f}", ha="center", fontsize=8)
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "model_comparison.png", dpi=130)
    plt.close(fig)


def fig_confusion():
    import joblib
    X = np.load(config.X_PATH)
    y = np.load(config.Y_PATH, allow_pickle=True)
    s = np.load(config.SPLITS_PATH, allow_pickle=True)
    ens = joblib.load(config.ENSEMBLE_PATH)["ensemble"]
    te = s == "test"
    pred = ens.predict(X[te])
    labels = sorted(np.unique(y))
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y[te], pred, labels=labels)
    cmn = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_xticklabels([l.split()[-1] for l in labels],
                                                rotation=20)
    ax.set_yticks(range(4)); ax.set_yticklabels([l.split()[-1] for l in labels])
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Ensemble confusion (per-segment, test)")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(FIG_DIR / "confusion.png", dpi=130)
    plt.close(fig)


def fig_spectrograms():
    """One example 10s log-mel spectrogram per composer (the CNN's input)."""
    import pandas as pd
    import step5_cnn as cnn
    manifest = pd.read_csv(config.MANIFEST_CSV)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, composer in zip(axes.ravel(), sorted(config.COMPOSERS)):
        row = manifest[(manifest.split == "test") &
                       (manifest.canonical_composer == composer)].iloc[0]
        sp = cnn._spec_path(row.local_path)
        spec = np.load(sp, mmap_mode="r")
        s = spec[len(spec) // 2]                       # a middle segment
        im = ax.imshow(s, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(composer.split()[-1]); ax.set_xlabel("time frames")
        ax.set_ylabel("mel bin")
    fig.suptitle("Log-mel spectrograms of 10s segments (CNN input)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "spectrograms.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    fig_model_comparison()
    fig_confusion()
    fig_spectrograms()
    print(f"Figures written to {FIG_DIR}")
