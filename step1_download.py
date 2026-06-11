"""Step 1 — parse MAESTRO metadata, filter to the 4 target composers, report
per-composer counts, and download up to PER_COMPOSER recordings each
(train-prioritised) from Google Cloud Storage. Resumable: already-downloaded
files are skipped.
"""
import sys
from pathlib import Path

import pandas as pd
from remotezip import RemoteZip

import config


def select_recordings(df: pd.DataFrame) -> pd.DataFrame:
    """Pick PER_COMPOSER recordings per composer.

    Train split is the priority and makes up the majority of every selection,
    but a small number of test/validation recordings are reserved so the
    official MAESTRO split is usable for evaluation in Step 4.
    """
    picked = []
    for composer in config.COMPOSERS:
        rows = df[df.canonical_composer == composer]
        by = {s: rows[rows.split == s] for s in ("train", "validation", "test")}

        n_test = min(config.RESERVE_TEST, len(by["test"]))
        n_val = min(config.RESERVE_VAL, len(by["validation"]))
        n_train = min(len(by["train"]), config.PER_COMPOSER - n_test - n_val)

        chosen = pd.concat([
            by["train"].head(n_train),
            by["validation"].head(n_val),
            by["test"].head(n_test),
        ])
        # Backfill from any remaining rows if a split was short.
        if len(chosen) < config.PER_COMPOSER:
            remaining = rows.drop(chosen.index)
            chosen = pd.concat([chosen, remaining.head(config.PER_COMPOSER - len(chosen))])
        picked.append(chosen.head(config.PER_COMPOSER))

    out = pd.concat(picked).reset_index(drop=True)
    out["local_path"] = out.audio_filename.apply(
        lambda f: str(config.AUDIO_DIR / f))
    return out


def extract_member(zf: RemoteZip, member: str, dest: Path) -> None:
    """Range-extract one zip member to disk; crash-safe via a .part temp file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return  # already have it
    tmp = dest.with_suffix(dest.suffix + ".part")
    with zf.open(member) as src, open(tmp, "wb") as out:
        while True:
            chunk = src.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.rename(dest)


def main():
    df = pd.read_csv(config.METADATA_CSV)
    sub = df[df.canonical_composer.isin(config.COMPOSERS)].copy()

    print("=" * 60)
    print("Recordings available per target composer (full dataset):")
    print("=" * 60)
    counts = sub.canonical_composer.value_counts()
    for composer in config.COMPOSERS:
        print(f"  {composer:28s} {counts.get(composer, 0):4d}")
    print(f"  {'TOTAL':28s} {len(sub):4d}")

    manifest = select_recordings(sub)
    manifest.to_csv(config.MANIFEST_CSV, index=False)

    print("\nSelected for download (train-prioritised), split breakdown:")
    print(pd.crosstab(manifest.canonical_composer, manifest.split))

    n = len(manifest)
    print(f"\nExtracting {n} recordings from {config.ZIP_URL}")
    print("(HTTP range requests — only the needed members are fetched)\n")
    with RemoteZip(config.ZIP_URL) as zf:
        for i, row in manifest.iterrows():
            dest = Path(row.local_path)
            member = config.ZIP_MEMBER_PREFIX + row.audio_filename
            status = "exists" if dest.exists() and dest.stat().st_size else "fetching"
            print(f"[{i + 1:>2}/{n}] {status:9s} {row.audio_filename}", flush=True)
            try:
                extract_member(zf, member, dest)
            except Exception as e:  # noqa: BLE001
                print(f"        !! failed: {e}", file=sys.stderr, flush=True)

    have = sum(1 for _, r in manifest.iterrows() if Path(r.local_path).exists())
    print(f"\nDownloaded/present: {have}/{n} files.")
    print(f"Manifest written to {config.MANIFEST_CSV}")


if __name__ == "__main__":
    main()
