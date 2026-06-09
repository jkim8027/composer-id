"""Step 5 (bonus) — a small CNN on log-mel spectrograms.

Hand-crafted aggregate features (Step 3) throw away the within-window time-
frequency structure, which caps per-segment accuracy around ~0.60. This script
feeds each 10-second window's *log-mel spectrogram* (128 x ~216) to a compact
CNN so convolutions can learn local patterns directly.

It reuses the same 10s segmentation and the official MAESTRO split:
  train      -> optimise weights
  validation -> early stopping / model selection
  test       -> held-out evaluation (per-segment, per-recording, per-class)

Spectrograms are cached per recording (resumable, memory-mapped at train time),
so audio is never all loaded at once.

Usage:
  python step5_cnn.py                 # build cache, train, evaluate, save model
  python step5_cnn.py predict a.wav   # per-segment composer for one file
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import librosa

import config

# --- spectrogram settings ---------------------------------------------------
N_FFT = 2048
HOP = 1024                       # 10s @ 22050 -> 216 frames
N_MELS = 128
SPEC_DIR = config.FEATURE_DIR / "specs"
SPEC_DIR.mkdir(parents=True, exist_ok=True)
CNN_PATH = config.MODEL_DIR / "cnn.pt"
LABELS = sorted(config.COMPOSERS)
LBL2ID = {c: i for i, c in enumerate(LABELS)}


# --- spectrogram extraction + caching ---------------------------------------
def logmel(audio, sr=config.SR):
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=N_FFT,
                                         hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def _spec_path(local_path: str) -> Path:
    h = hashlib.md5(local_path.encode()).hexdigest()[:16]
    return SPEC_DIR / f"{Path(local_path).stem[:40]}_{h}.npy"


def cache_recording(local_path: str) -> Path | None:
    from step2_segment import iter_segments
    out = _spec_path(local_path)
    if out.exists():
        return out
    specs = [logmel(seg.audio) for seg in iter_segments(local_path)]
    if not specs:
        return None
    arr = np.stack(specs)                       # (n_seg, 128, T)
    tmp = out.with_suffix(".part.npy")
    np.save(tmp, arr)
    tmp.rename(out)
    return out


def _cache_worker(path):
    import warnings
    warnings.filterwarnings("ignore")
    return path, cache_recording(path)


def build_cache(manifest):
    import os
    from concurrent.futures import ProcessPoolExecutor
    paths = [r.local_path for _, r in manifest.iterrows()
             if Path(r.local_path).exists() and not _spec_path(r.local_path).exists()]
    if paths:
        workers = min(8, os.cpu_count() or 4)
        print(f"Caching spectrograms for {len(paths)} recordings on {workers} "
              f"workers ...", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, (p, _) in enumerate(ex.map(_cache_worker, paths), 1):
                print(f"  [{i}/{len(paths)}] {Path(p).name}", flush=True)
    else:
        print("Spectrogram cache already complete.", flush=True)


def build_index(manifest):
    """Flat list of (spec_path, local_idx, label_id, split, group) per segment."""
    index = []
    for gid, (_, row) in enumerate(manifest.iterrows()):
        sp = _spec_path(row.local_path)
        if not sp.exists():
            continue
        n = np.load(sp, mmap_mode="r").shape[0]
        lid = LBL2ID[row.canonical_composer]
        for j in range(n):
            index.append((str(sp), j, lid, row.split, gid))
    return index


# --- torch dataset / model (imported lazily so non-torch steps still run) ----
def _make_torch():
    import torch
    from torch.utils.data import Dataset

    class SpecDataset(Dataset):
        def __init__(self, index, augment=False):
            self.index = index
            self.augment = augment
            self._mm = {}

        def __len__(self):
            return len(self.index)

        def _arr(self, path):
            mm = self._mm.get(path)
            if mm is None:
                mm = np.load(path, mmap_mode="r")
                self._mm[path] = mm
            return mm

        def _specaug(self, x):
            # SpecAugment: zero out a couple of freq/time bands (post-standardise
            # mean is 0, so 0 == mean). Forces invariance to recording-specific
            # spectral detail -> less memorisation of individual recordings.
            F, T = x.shape
            for _ in range(2):
                f = np.random.randint(0, 16)
                f0 = np.random.randint(0, max(1, F - f))
                x[f0:f0 + f, :] = 0.0
            for _ in range(2):
                t = np.random.randint(0, 24)
                t0 = np.random.randint(0, max(1, T - t))
                x[:, t0:t0 + t] = 0.0
            return x

        def __getitem__(self, i):
            path, j, lid, _, _ = self.index[i]
            x = np.asarray(self._arr(path)[j], dtype=np.float32)
            x = (x - x.mean()) / (x.std() + 1e-6)          # per-sample standardise
            if self.augment:
                x = self._specaug(x.copy())
            return torch.from_numpy(x)[None], lid          # (1,128,T), label

    class CNN(torch.nn.Module):
        def __init__(self, n_classes):
            super().__init__()
            nn = torch.nn

            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1),
                                     nn.BatchNorm2d(o), nn.ReLU(),
                                     nn.MaxPool2d(2))
            self.features = nn.Sequential(block(1, 16), block(16, 32),
                                          block(32, 64), block(64, 128))
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                      nn.Dropout(0.5), nn.Linear(128, 64),
                                      nn.ReLU(), nn.Dropout(0.5),
                                      nn.Linear(64, n_classes))

        def forward(self, x):
            return self.head(self.features(x))

    return torch, SpecDataset, CNN


def _device(torch):
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --- training ---------------------------------------------------------------
def train():
    import pandas as pd
    from collections import Counter
    from sklearn.metrics import classification_report
    torch, SpecDataset, CNN = _make_torch()
    from torch.utils.data import DataLoader

    torch.manual_seed(0)
    np.random.seed(0)

    manifest = pd.read_csv(config.MANIFEST_CSV)
    build_cache(manifest)
    index = build_index(manifest)

    tr = [r for r in index if r[3] == "train"]
    va = [r for r in index if r[3] == "validation"]
    te = [r for r in index if r[3] == "test"]
    print(f"Segments  train={len(tr)} val={len(va)} test={len(te)}  "
          f"spec={N_MELS}x{np.load(tr[0][0], mmap_mode='r').shape[2]}")

    dev = _device(torch)
    print(f"Device: {dev}")

    # class weights (inverse frequency) to counter the Chopin imbalance
    cnt = Counter(r[2] for r in tr)
    w = np.array([len(tr) / (len(LABELS) * cnt[i]) for i in range(len(LABELS))],
                 dtype=np.float32)
    class_w = torch.tensor(w, device=dev)

    dl_tr = DataLoader(SpecDataset(tr, augment=True), batch_size=64,
                       shuffle=True, num_workers=0)
    dl_va = DataLoader(SpecDataset(va), batch_size=128, num_workers=0)
    dl_te = DataLoader(SpecDataset(te), batch_size=128, num_workers=0)

    MAX_EPOCHS = 60
    model = CNN(len(LABELS)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
    lossf = torch.nn.CrossEntropyLoss(weight=class_w)

    @torch.no_grad()
    def evaluate(dl):
        model.eval()
        preds, ys = [], []
        for xb, yb in dl:
            out = model(xb.to(dev))
            preds.append(out.argmax(1).cpu().numpy())
            ys.append(yb.numpy())
        return np.concatenate(preds), np.concatenate(ys)

    from sklearn.metrics import f1_score
    best_f1, best_state, patience, wait = 0.0, None, 10, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tot = correct = 0
        run = 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            out = model(xb)
            loss = lossf(out, yb)
            loss.backward()
            opt.step()
            run += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            tot += len(yb)
        sched.step()
        vp, vy = evaluate(dl_va)
        vacc = (vp == vy).mean()
        vf1 = f1_score(vy, vp, average="macro")
        print(f"  epoch {epoch:02d}  train_loss={run / tot:.3f} "
              f"train_acc={correct / tot:.3f}  val_acc={vacc:.3f} "
              f"val_f1={vf1:.3f}", flush=True)
        if vf1 > best_f1:                       # select on macro-F1 (more stable)
            best_f1, wait = vf1, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(f"  early stop (best val macro-F1={best_f1:.3f})")
                break

    model.load_state_dict(best_state)

    # --- test evaluation ---
    tp, ty = evaluate(dl_te)
    seg_acc = (tp == ty).mean()
    groups = np.array([r[4] for r in te])
    rec_c = rec_t = 0
    for g in np.unique(groups):
        m = groups == g
        vals, c = np.unique(tp[m], return_counts=True)
        rec_c += vals[c.argmax()] == ty[m][0]
        rec_t += 1
    rec_acc = rec_c / rec_t

    print("\n" + "=" * 50)
    print("CNN test results")
    print("=" * 50)
    print(classification_report(ty, tp, target_names=[l.split()[-1] for l in LABELS],
                                zero_division=0, digits=3))
    print(f"per-SEGMENT   accuracy: {seg_acc:.3f}")
    print(f"per-RECORDING accuracy: {rec_acc:.3f}  (n={rec_t} recordings)")

    torch.save({"state_dict": best_state, "labels": LABELS,
                "spec": {"n_fft": N_FFT, "hop": HOP, "n_mels": N_MELS}}, CNN_PATH)
    print(f"\nSaved CNN -> {CNN_PATH}")


# --- inference on a single file ---------------------------------------------
def predict(wav):
    from step2_segment import iter_segments
    torch, _, CNN = _make_torch()
    if not CNN_PATH.exists():
        raise SystemExit("No trained CNN. Run `python step5_cnn.py` first.")
    blob = torch.load(CNN_PATH, map_location="cpu")
    labels = blob["labels"]
    model = CNN(len(labels))
    model.load_state_dict(blob["state_dict"])
    model.eval()

    def fmt(s):
        m, s = divmod(int(s), 60)
        return f"{m:02d}:{s:02d}"

    print(f"\nCNN predictions for {wav}")
    print(f"{'segment':>15s}  {'composer':28s}  confidence")
    print("-" * 60)
    votes = []
    with torch.no_grad():
        for seg in iter_segments(wav):
            x = logmel(seg.audio)
            x = (x - x.mean()) / (x.std() + 1e-6)
            t = torch.from_numpy(x)[None, None]
            prob = model(t).softmax(1)[0].numpy()
            k = int(prob.argmax())
            votes.append(labels[k])
            print(f"{fmt(seg.start)}-{fmt(seg.end):>5s}  {labels[k]:28s}  "
                  f"{prob[k]:5.0%}")
    if votes:
        vals, c = np.unique(votes, return_counts=True)
        print("-" * 60)
        print(f"Overall (segment majority): {vals[c.argmax()]} "
              f"[{c.max()}/{len(votes)} segments]")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "predict":
        predict(sys.argv[2])
    else:
        train()
