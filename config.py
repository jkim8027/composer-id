"""Shared configuration for the composer-identification pipeline."""
from pathlib import Path

# --- Target composers -------------------------------------------------------
COMPOSERS = [
    "Johann Sebastian Bach",
    "Ludwig van Beethoven",
    "Wolfgang Amadeus Mozart",
    "Frédéric Chopin",
]

# --- Data source ------------------------------------------------------------
# The brief's base URL hosts the metadata but NOT individual recordings: in
# v3.0.0 the per-file WAVs only exist inside maestro-v3.0.0.zip (108 GB). GCS
# supports HTTP range requests, so we extract just the 80 needed members from
# the zip's central directory instead of downloading the whole archive.
BASE_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/"
ZIP_URL = BASE_URL + "maestro-v3.0.0.zip"
ZIP_MEMBER_PREFIX = "maestro-v3.0.0/"   # members are prefixed with this

# --- Local paths ------------------------------------------------------------
# NOTE: the brief asked for "/maestro/audio". On macOS the filesystem root is
# not writable without sudo, so the project keeps everything under the repo.
# Override AUDIO_DIR by editing this file if you really want an absolute path.
ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "maestro" / "audio"
DATA_DIR = ROOT / "data"
FEATURE_DIR = ROOT / "features"
FEATURE_CACHE_DIR = FEATURE_DIR / "cache"   # per-recording feature caches
MODEL_DIR = ROOT / "models"

METADATA_CSV = DATA_DIR / "maestro-v3.0.0.csv"
MANIFEST_CSV = DATA_DIR / "manifest.csv"     # the 80 selected recordings

# Saved feature matrix / labels (Step 3 outputs)
X_PATH = FEATURE_DIR / "X.npy"
Y_PATH = FEATURE_DIR / "y.npy"
GROUPS_PATH = FEATURE_DIR / "groups.npy"     # recording id per segment
SPLITS_PATH = FEATURE_DIR / "splits.npy"     # maestro split per segment
META_PATH = FEATURE_DIR / "feature_meta.json"

ENSEMBLE_PATH = MODEL_DIR / "ensemble.joblib"

# --- Selection policy (Step 1) ----------------------------------------------
PER_COMPOSER = 100         # recordings to download per composer
                           # (Mozart maxes out at 38 available; that's fine)
# Train is prioritised, but test/validation recordings are reserved so Step 4
# can evaluate on the official MAESTRO split and tune on a real validation fold.
# Reserves are set high enough to capture the FULL official test/val splits
# (capped by availability), so evaluation uses every held-out recording.
RESERVE_TEST = 30
RESERVE_VAL = 35

# --- Audio / segmentation (Step 2) ------------------------------------------
SR = 22050                 # resample everything to this rate
SEGMENT_SECONDS = 10
SEGMENT_SAMPLES = SR * SEGMENT_SECONDS

# --- Feature extraction (Step 3) --------------------------------------------
N_MFCC = 13
N_CHROMA = 12
N_MELS = 128

for _d in (AUDIO_DIR, DATA_DIR, FEATURE_DIR, FEATURE_CACHE_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)
