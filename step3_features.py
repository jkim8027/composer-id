"""Step 3 — feature extraction.

For every 10-second segment we build a single flat 465-d float32 vector:
  * time-varying blocks, each aggregated over time with mean / std / skew (3x):
      13 MFCC + 13 Δ + 13 ΔΔ, 12 chroma_cqt, 6 tonnetz, 7 spectral-contrast,
      spectral centroid / bandwidth / rolloff / flatness, zero-crossing rate
      -> 69 rows x 3 stats = 207
  * 128-band mel (dB) -> mean + std                                   = 256
  * scalars: tempo, onset rate                                        =   2
                                                                  total = 465
(FEATURE_DIM below is computed from the layout, so the count stays in sync.)

Audio is processed lazily, one recording at a time (via step2's generator), and
per-recording feature blocks are cached to features/cache/*.npz so a crash or
re-run never recomputes finished files. The combined matrix is written to
X.npy / y.npy (+ groups.npy and splits.npy) at the end.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import skew
import librosa

import config
from step2_segment import iter_segments

# --- feature layout ---------------------------------------------------------
# Time-varying blocks, each aggregated over time with mean / std / skew.
# (name, n_rows) — order MUST match _time_matrices() below.
TIME_BLOCKS = [
    ("mfcc", config.N_MFCC), ("mfcc_d1", config.N_MFCC), ("mfcc_d2", config.N_MFCC),
    ("chroma_cqt", config.N_CHROMA), ("tonnetz", 6), ("contrast", 7),
    ("centroid", 1), ("bandwidth", 1), ("rolloff", 1), ("flatness", 1), ("zcr", 1),
]
TIME_STATS = ("mean", "std", "skew")
# The mel spectrogram (brief requirement) is kept with mean+std only so its 128
# bands don't dwarf the harmonic/rhythmic features.
MEL_STATS = ("mean", "std")
SCALARS = ["tempo", "onset_rate"]

FEATURE_DIM = (sum(k for _, k in TIME_BLOCKS) * len(TIME_STATS)
               + config.N_MELS * len(MEL_STATS) + len(SCALARS))


def _stats(mat: np.ndarray, which) -> np.ndarray:
    mat = np.atleast_2d(mat)
    out = []
    for st in which:
        if st == "mean":
            out.append(mat.mean(axis=1))
        elif st == "std":
            out.append(mat.std(axis=1))
        elif st == "skew":
            out.append(skew(mat, axis=1))
    return np.concatenate(out)


def _time_matrices(audio, sr):
    """Return the time-varying feature matrices, in TIME_BLOCKS order."""
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=config.N_MFCC)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    return [
        mfcc, d1, d2,
        librosa.feature.chroma_cqt(y=audio, sr=sr, n_chroma=config.N_CHROMA),
        librosa.feature.tonnetz(y=audio, sr=sr),
        librosa.feature.spectral_contrast(y=audio, sr=sr),         # 7 bands
        librosa.feature.spectral_centroid(y=audio, sr=sr),
        librosa.feature.spectral_bandwidth(y=audio, sr=sr),
        librosa.feature.spectral_rolloff(y=audio, sr=sr),
        librosa.feature.spectral_flatness(y=audio),
        librosa.feature.zero_crossing_rate(y=audio),
    ]


def extract_features(audio: np.ndarray, sr: int = config.SR) -> np.ndarray:
    """Flat feature vector for one 10s segment: timbre + dynamics (delta MFCC)
    + harmony (chroma_cqt, tonnetz) + texture (contrast/rolloff/...) + rhythm
    (tempo, onset rate) + the mel spectrogram."""
    parts = [_stats(m, TIME_STATS) for m in _time_matrices(audio, sr)]

    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=config.N_MELS)
    parts.append(_stats(librosa.power_to_db(mel, ref=np.max), MEL_STATS))

    tempo = float(np.atleast_1d(librosa.feature.tempo(y=audio, sr=sr))[0])
    onsets = librosa.onset.onset_detect(y=audio, sr=sr, units="time")
    onset_rate = len(onsets) / (len(audio) / sr)
    parts.append(np.array([tempo, onset_rate]))

    v = np.concatenate(parts).astype(np.float32)
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def feature_names() -> list[str]:
    names = []
    for prefix, k in TIME_BLOCKS:
        for st in TIME_STATS:
            names += [f"{prefix}{i}_{st}" for i in range(k)]
    for st in MEL_STATS:
        names += [f"mel{i}_{st}" for i in range(config.N_MELS)]
    names += SCALARS
    return names


def _cache_path(local_path: str) -> Path:
    h = hashlib.md5(local_path.encode()).hexdigest()[:16]
    stem = Path(local_path).stem[:40]
    return config.FEATURE_CACHE_DIR / f"{stem}_{h}.npz"


def process_recording(local_path: str, label: str) -> np.ndarray | None:
    """Extract features for every segment of one recording, with caching."""
    cache = _cache_path(local_path)
    if cache.exists():
        return np.load(cache)["X"]
    feats = []
    for seg in iter_segments(local_path, label):  # lazy: one segment at a time
        feats.append(extract_features(seg.audio))
    if not feats:
        return None
    X = np.vstack(feats).astype(np.float32)
    # Write via a file handle so numpy doesn't auto-append ".npz" to the temp
    # name; rename into place only once fully written (crash-safe).
    tmp = cache.with_suffix(".part")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, X=X)
    tmp.rename(cache)
    return X


def _worker(item):
    import warnings
    warnings.filterwarnings("ignore")
    idx, path, label = item
    X = process_recording(path, label)   # computes + caches (or reads cache)
    return idx, (0 if X is None else len(X))


def main():
    import os
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    manifest = pd.read_csv(config.MANIFEST_CSV)

    # --- parallel extraction across recordings (each file independent+cached) ---
    items = [(i, row.local_path, row.canonical_composer)
             for i, row in manifest.iterrows() if Path(row.local_path).exists()]
    workers = min(8, os.cpu_count() or 4)
    print(f"Extracting features for {len(items)} recordings on {workers} workers"
          f" (feature dim={FEATURE_DIM}) ...", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, ns in ex.map(_worker, items):
            done += 1
            print(f"  [{done:>3}/{len(items)}] rec#{idx} -> {ns} segs", flush=True)

    # --- deterministic assembly from caches (manifest order) ---
    X_parts, y_parts, group_parts, split_parts = [], [], [], []
    for i, row in manifest.iterrows():
        path = row.local_path
        if not Path(path).exists():
            continue
        X = process_recording(path, row.canonical_composer)  # cache hit
        if X is None:
            continue
        X_parts.append(X)
        y_parts.append(np.full(len(X), row.canonical_composer, dtype=object))
        group_parts.append(np.full(len(X), i, dtype=np.int32))
        split_parts.append(np.full(len(X), row.split, dtype=object))

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    groups = np.concatenate(group_parts)
    splits = np.concatenate(split_parts)

    np.save(config.X_PATH, X)
    np.save(config.Y_PATH, y)
    np.save(config.GROUPS_PATH, groups)
    np.save(config.SPLITS_PATH, splits)
    config.META_PATH.write_text(json.dumps({
        "feature_dim": int(X.shape[1]),
        "n_segments": int(X.shape[0]),
        "feature_names": feature_names(),
        "sr": config.SR,
        "segment_seconds": config.SEGMENT_SECONDS,
    }, indent=2))

    print(f"\nFeature matrix: {X.shape}  (dim should be {FEATURE_DIM})")
    print("Segments per composer:")
    import collections
    for c, cnt in sorted(collections.Counter(y).items()):
        print(f"  {c:28s} {cnt:5d}")
    print(f"Saved -> {config.X_PATH}, {config.Y_PATH}")


if __name__ == "__main__":
    main()
