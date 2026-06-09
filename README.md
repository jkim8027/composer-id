# Composer Identification (MAESTRO)

Classifies 10-second piano-audio segments among four composers — **Bach,
Beethoven, Mozart, Chopin** — from the MAESTRO v3.0.0 dataset, using both
classical ML on hand-crafted audio features and a CNN on log-mel spectrograms.

**Project website:** `https://USERNAME.github.io/composer-id/` (see `docs/`).

## Results (held-out MAESTRO test split)

| Model | per-segment acc | per-recording acc |
|-------|:---:|:---:|
| SVM | 0.603 | 0.760 |
| Random Forest | 0.549 | 0.760 |
| KNN | 0.444 | 0.560 |
| Logistic Regression | 0.587 | **0.800** |
| Gradient Boosting | 0.569 | 0.760 |
| Hard-vote ensemble | 0.585 | 0.760 |
| CNN (log-mel + SpecAugment) | **0.610** | 0.680 |

Four-class chance is 0.25. *Per-recording* = majority vote over a piece's
segments (the realistic task). The CNN narrowly leads per-segment but does not
beat the classical models per-recording — with only ~31 training recordings per
composer it tends to memorize individual recordings, so the practical bottleneck
is the number of distinct recordings, not model capacity. Chopin is the hardest
class (confused with Beethoven); Bach and Mozart are easiest.

## Pipeline

| Step | Script | What it does |
|------|--------|--------------|
| 1 | `step1_download.py` | Filter metadata to the 4 composers, print counts, fetch 40 recordings each (train-prioritised) into `maestro/audio/`. |
| 2 | `step2_segment.py` | Lazily split each WAV into fixed 10s non-overlapping windows (remainder < 10s skipped). |
| 3 | `step3_features.py` | Per segment (mean/std/skew over time): MFCC + Δ + ΔΔ, chroma_cqt, tonnetz, spectral contrast/centroid/bandwidth/rolloff/flatness, ZCR; plus mel(dB) mean+std and tempo + onset-rate scalars → a flat **465-d** vector. Parallel across recordings, cached; writes `features/X.npy`, `y.npy`, `groups.npy`, `splits.npy`. |
| 4 | `step4_classify.py` | Train SVM, Random Forest, KNN, Logistic Regression, Gradient Boosting + a hard-voting (majority) ensemble. SVM/RF/LogReg use `class_weight="balanced"`; SVM (C, gamma) and RF (n_estimators, max_depth, max_features) are tuned by macro-F1 on the official `validation` split, then refit on train+val and evaluated on `test`. Prints per-class P/R/F1 plus both **per-segment** and **per-recording** (majority-vote) accuracy. Saves `models/ensemble.joblib`. |
| 5 | `predict.py` | `python predict.py file.wav` → composer per 10s segment with timestamp + vote-share confidence. |
| 5b | `step5_cnn.py` | (optional, PyTorch) CNN on log-mel spectrograms of each 10s window — caches spectrograms, trains with SpecAugment + class balancing on the official split, reports per-segment/per-recording/per-class. `python step5_cnn.py` to train, `python step5_cnn.py predict file.wav` to infer. |

## Run

```bash
python3 -m venv venv && source venv/bin/activate
pip install numpy pandas scikit-learn librosa soundfile requests remotezip
python step1_download.py      # 40 recordings/composer, ~16 GB of audio
python step3_features.py      # builds the feature matrix (resumable)
python step4_classify.py      # trains + evaluates, saves the ensemble
python predict.py maestro/audio/<year>/<file>.wav
```

`config.py` holds all paths and knobs (composers, segment length, sample rate,
feature dims, selection policy).

## Notes / deviations from the brief

- **Audio source.** The brief's base URL hosts the MAESTRO *metadata* but not
  individual recordings — in v3.0.0 the per-file WAVs only live inside
  `maestro-v3.0.0.zip` (108 GB). Rather than download the whole archive, Step 1
  uses HTTP **range requests** (`remotezip`) to extract only the 158 needed
  members. Same dataset, same `audio_filename` paths, ~16 GB instead of 108 GB.
- **Output folder.** The brief said `/maestro/audio`; the macOS filesystem root
  isn't writable without `sudo`, so audio is saved under the repo at
  `maestro/audio/` (configurable in `config.py`).
- **Train/test split.** Train was prioritised, but a few `test`/`validation`
  recordings per composer are reserved (see `RESERVE_TEST`/`RESERVE_VAL`) so the
  official MAESTRO split yields a non-empty test set in Step 4. Segments inherit
  their recording's split, so no recording is split across train/test.
- **Ensemble.** "Majority vote" → `VotingClassifier(voting="hard")`. Confidence
  in `predict.py` is the fraction of the 5 base models backing the winner.

## Repository layout

```
config.py            Shared paths + knobs (composers, SR, segment length, dims).
step1_download.py    Select + range-extract 40 recordings/composer from MAESTRO.
step2_segment.py     Lazy 10s-window segmentation (generator).
step3_features.py    465-d feature extraction (parallel, per-recording cache).
step4_classify.py    Train/tune 5 models + hard-vote ensemble; metrics report.
step5_cnn.py         (optional) CNN on log-mel spectrograms (PyTorch).
predict.py           CLI inference with the classical ensemble.
make_figures.py      Generates the website figures into docs/figures/.
requirements.txt     Pinned dependencies.
docs/                Project website (GitHub Pages): index.html, figures/, audio/.
data/manifest.csv    The 158 selected recordings (committed; small).
maestro/, features/, models/   Generated artifacts (gitignored; reproducible).
```

## Website / reproducing the figures

The site in `docs/` is a single static `index.html` (plus generated figures and
short `.mp3` clips) ready for **GitHub Pages** (Settings → Pages → deploy from
`main` / `docs`). Regenerate assets after running the pipeline:

```bash
python make_figures.py                       # docs/figures/*.png
# short audio clips (example):
ffmpeg -ss 60 -t 30 -i <test.wav> -ac 1 -ar 22050 -b:a 128k docs/audio/<name>.mp3
```

## Acknowledgments & citations

- **Dataset — MAESTRO v3.0.0.** Curtis Hawthorne, Andriy Stasyuk, Adam Roberts,
  Ian Simon, Cheng-Zhi Anna Huang, Sander Dieleman, Erich Elsen, Jesse Engel,
  Douglas Eck. *Enabling Factorized Piano Music Modeling and Generation with the
  MAESTRO Dataset.* ICLR 2019. Licensed CC BY-NC-SA 4.0.
  <https://magenta.tensorflow.org/datasets/maestro>
- **librosa** — McFee et al., audio feature extraction. <https://librosa.org>
- **scikit-learn** — Pedregosa et al., JMLR 2011. <https://scikit-learn.org>
- **PyTorch** — Paszke et al., NeurIPS 2019. <https://pytorch.org>
- **SpecAugment** — Park et al., *SpecAugment: A Simple Data Augmentation Method
  for Automatic Speech Recognition*, Interspeech 2019 (used to regularize the CNN).
- **remotezip** — range-request extraction of single zip members.
  <https://pypi.org/project/remotezip/>

This project was written from scratch for the course; the building blocks above
are standard open-source libraries / published methods, cited accordingly.

## License

Code: MIT (see `LICENSE`). The MAESTRO dataset is **not** covered by this
license — it remains CC BY-NC-SA 4.0 from Google/Magenta.
