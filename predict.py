"""Step 5 — inference.

Usage:
    python predict.py path/to/recording.wav

Segments the file into 10-second windows, extracts the same features used for
training, runs the saved majority-vote ensemble, and prints the predicted
composer for each segment with a timestamp and a confidence score (the fraction
of the 5 base classifiers that agreed on the winning label).
"""
import argparse
from pathlib import Path

import numpy as np
import joblib

import config
from step2_segment import iter_segments
from step3_features import extract_features


def _fmt_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def load_ensemble():
    if not config.ENSEMBLE_PATH.exists():
        raise SystemExit(f"No trained model at {config.ENSEMBLE_PATH}. "
                         f"Run step4_classify.py first.")
    blob = joblib.load(config.ENSEMBLE_PATH)
    return blob["ensemble"]


def predict_file(path: str):
    # The ensemble is a hard-voting VotingClassifier whose base estimators are
    # self-contained pipelines (each scales its own input), so features are fed
    # in raw.
    voting = load_ensemble()

    results = []
    for seg in iter_segments(path, label=""):          # lazy, one window at a time
        x = extract_features(seg.audio).reshape(1, -1)
        # Hard-voting confidence: share of base estimators backing the winner.
        base_preds = np.array([est.predict(x)[0] for est in voting.estimators_])
        winner_enc = np.bincount(base_preds).argmax()
        confidence = (base_preds == winner_enc).mean()
        label = voting.le_.inverse_transform([winner_enc])[0]
        results.append((seg.start, seg.end, label, confidence))
    return results


def main():
    ap = argparse.ArgumentParser(description="Predict composer per 10s segment.")
    ap.add_argument("wav", help="path to a WAV file")
    args = ap.parse_args()

    if not Path(args.wav).exists():
        raise SystemExit(f"File not found: {args.wav}")

    results = predict_file(args.wav)
    if not results:
        raise SystemExit("No full 10-second segments found in the file.")

    print(f"\nPredictions for {args.wav}")
    print(f"{'segment':>15s}  {'composer':28s}  confidence")
    print("-" * 60)
    for start, end, label, conf in results:
        span = f"{_fmt_ts(start)}-{_fmt_ts(end)}"
        print(f"{span:>15s}  {label:28s}  {conf:5.0%}")

    # Overall majority across the whole file.
    labels = [r[2] for r in results]
    vals, counts = np.unique(labels, return_counts=True)
    overall = vals[counts.argmax()]
    print("-" * 60)
    print(f"Overall (segment majority): {overall}  "
          f"[{counts.max()}/{len(labels)} segments]")


if __name__ == "__main__":
    main()
