"""Step 2 — audio segmentation.

Splits a WAV file into fixed 10-second, non-overlapping windows. Segments are
yielded lazily (a generator) so we never hold a whole recording's worth of
windows — let alone the whole dataset — in memory at once. Windows shorter than
10 seconds (the trailing remainder) are skipped.
"""
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import librosa

import config


@dataclass
class Segment:
    label: str          # composer (empty for inference on unknown audio)
    audio: np.ndarray   # mono float32 samples, length == SEGMENT_SAMPLES
    start: float        # seconds
    end: float          # seconds


def iter_segments(path: str, label: str = "",
                  sr: int = config.SR,
                  seg_samples: int = config.SEGMENT_SAMPLES) -> Iterator[Segment]:
    """Yield fixed-length 10s segments from one audio file, lazily."""
    # Load the whole file once (mono). librosa streams the decode internally;
    # we still only keep one recording in memory, then slice views from it.
    y, _ = librosa.load(path, sr=sr, mono=True)
    seg_seconds = seg_samples / sr
    n_full = len(y) // seg_samples
    for i in range(n_full):
        s = i * seg_samples
        yield Segment(
            label=label,
            audio=y[s:s + seg_samples],
            start=i * seg_seconds,
            end=(i + 1) * seg_seconds,
        )


def count_segments(path: str) -> int:
    """How many full 10s windows a file yields (without extracting features)."""
    dur = librosa.get_duration(path=path)
    return int(dur // config.SEGMENT_SECONDS)


def main():
    """Report segment counts across the downloaded manifest."""
    import pandas as pd
    manifest = pd.read_csv(config.MANIFEST_CSV)
    total = 0
    per_composer = {}
    for _, row in manifest.iterrows():
        from pathlib import Path
        if not Path(row.local_path).exists():
            continue
        n = count_segments(row.local_path)
        total += n
        per_composer[row.canonical_composer] = \
            per_composer.get(row.canonical_composer, 0) + n
    print("10s segments per composer:")
    for c, n in sorted(per_composer.items()):
        print(f"  {c:28s} {n:6d}")
    print(f"  {'TOTAL':28s} {total:6d}")


if __name__ == "__main__":
    main()
