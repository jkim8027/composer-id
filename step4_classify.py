"""Step 4 — train & evaluate 5 classifiers + a majority-vote ensemble.

Uses the official MAESTRO split:
  * `train`       -> fit models
  * `validation`  -> select hyper-parameters (GridSearchCV, PredefinedSplit)
  * `test`        -> held-out evaluation
Segments inherit their recording's split, so no recording crosses folds.

Improvements over the baseline:
  * class_weight="balanced" on SVM / RF / LogReg to counter the Chopin bias
    (Chopin recordings are longer -> more segments).
  * Hyper-parameter tuning of the heavy hitters: SVM (C, gamma) and RF
    (n_estimators, max_depth, max_features), scored by macro-F1 on the
    validation fold (macro-F1 also discourages majority-class bias).

Each base model is a self-contained Pipeline (its own scaler where needed), so
the saved hard-voting ensemble needs no external preprocessing at inference.
"""
import numpy as np
import joblib
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.svm import SVC
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              VotingClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

import config


# --- model factories (each returns a self-contained, unfitted pipeline) ------
def make_svm(**p):
    return Pipeline([("scaler", StandardScaler()),
                     ("svc", SVC(kernel="rbf", class_weight="balanced",
                                 random_state=0, **p))])

def make_rf(**p):
    return Pipeline([("rf", RandomForestClassifier(class_weight="balanced",
                                                   n_jobs=-1, random_state=0, **p))])

def make_knn(**p):
    return Pipeline([("scaler", StandardScaler()),
                     ("knn", KNeighborsClassifier(n_neighbors=7, **p))])

def make_logreg(**p):
    return Pipeline([("scaler", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000,
                                               class_weight="balanced",
                                               random_state=0, **p))])

def make_gb(**p):
    return Pipeline([("gb", GradientBoostingClassifier(random_state=0, **p))])


def load_splits():
    X = np.load(config.X_PATH)
    y = np.load(config.Y_PATH, allow_pickle=True)
    s = np.load(config.SPLITS_PATH, allow_pickle=True)
    g = np.load(config.GROUPS_PATH)
    tr, va, te = s == "train", s == "validation", s == "test"
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te], g[te])


def recording_accuracy(y_true, y_pred, groups):
    """Majority-vote each recording's segment predictions, then score."""
    correct = total = 0
    for rid in np.unique(groups):
        m = groups == rid
        vals, cnts = np.unique(y_pred[m], return_counts=True)
        correct += vals[cnts.argmax()] == y_true[m][0]
        total += 1
    return correct / total, total


def tune(make_fn, grid, Xdev, ydev, ps):
    gs = GridSearchCV(make_fn(), grid, cv=ps, scoring="f1_macro",
                      n_jobs=-1, refit=False)
    gs.fit(Xdev, ydev)
    return gs.best_params_, gs.best_score_


def per_class_rows(name, y_true, y_pred, labels):
    rep = classification_report(y_true, y_pred, labels=labels,
                                output_dict=True, zero_division=0)
    return [(name, lab, rep[lab]["precision"], rep[lab]["recall"],
             rep[lab]["f1-score"]) for lab in labels], rep["accuracy"]


def main():
    (Xtr, ytr), (Xval, yval), (Xte, yte, gte) = load_splits()
    labels = sorted(np.unique(np.concatenate([ytr, yval, yte])))

    # Combine train+val with a PredefinedSplit so tuning trains on `train` and
    # scores on `validation`; the final models are then refit on train+val.
    Xdev = np.vstack([Xtr, Xval])
    ydev = np.concatenate([ytr, yval])
    ps = PredefinedSplit(np.array([-1] * len(Xtr) + [0] * len(Xval)))

    print(f"Segments  train={len(Xtr)}  val={len(Xval)}  test={len(Xte)}  "
          f"dim={Xdev.shape[1]}")
    print(f"Classes: {[l.split()[-1] for l in labels]}\n")

    # --- tune heavy hitters on the validation fold (macro-F1) ---
    print("Tuning SVM (C, gamma) and RF (n_estimators, max_depth, max_features)"
          " on the validation split ...", flush=True)
    svm_best, svm_score = tune(make_svm,
        {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 1e-2, 1e-3]},
        Xdev, ydev, ps)
    rf_best, rf_score = tune(make_rf,
        {"rf__n_estimators": [300, 600], "rf__max_depth": [None, 20, 30],
         "rf__max_features": ["sqrt", 0.1]},
        Xdev, ydev, ps)
    svm_p = {k.split("__")[1]: v for k, v in svm_best.items()}
    rf_p = {k.split("__")[1]: v for k, v in rf_best.items()}
    print(f"  SVM best {svm_p}  (val macro-F1={svm_score:.3f})")
    print(f"  RF  best {rf_p}  (val macro-F1={rf_score:.3f})\n")

    models = [
        ("svm", make_svm(**svm_p)),
        ("rf", make_rf(**rf_p)),
        ("knn", make_knn()),
        ("logreg", make_logreg()),
        ("gb", make_gb()),
    ]

    # --- individual models: refit on train+val, evaluate on test ---
    all_rows, accs, rec_accs = {}, {}, {}
    for name, est in models:
        m = clone(est).fit(Xdev, ydev)
        pred = m.predict(Xte)
        rows, acc = per_class_rows(name, yte, pred, labels)
        all_rows[name], accs[name] = rows, acc
        rec_accs[name], n_rec = recording_accuracy(yte, pred, gte)
        print(f"  trained {name:7s} seg-acc={acc:.3f} rec-acc={rec_accs[name]:.3f}",
              flush=True)

    # --- majority-vote (hard) ensemble ---
    ens = VotingClassifier([(n, clone(e)) for n, e in models], voting="hard")
    ens.fit(Xdev, ydev)
    pred = ens.predict(Xte)
    rows, acc = per_class_rows("ENSEMBLE", yte, pred, labels)
    all_rows["ENSEMBLE"], accs["ENSEMBLE"] = rows, acc
    rec_accs["ENSEMBLE"], n_rec = recording_accuracy(yte, pred, gte)
    print(f"  trained ENSEMBLE seg-acc={acc:.3f} rec-acc={rec_accs['ENSEMBLE']:.3f}\n",
          flush=True)

    joblib.dump({"ensemble": ens, "labels": labels}, config.ENSEMBLE_PATH)
    print(f"Saved ensemble -> {config.ENSEMBLE_PATH}\n")

    # --- comparison table ---
    short = {l: l.split()[-1] for l in labels}
    header = f"{'model':9s} {'composer':10s} {'prec':>6s} {'recall':>7s} {'f1':>6s}"
    print("=" * len(header)); print("PER-CLASS METRICS"); print("=" * len(header))
    print(header); print("-" * len(header))
    order = [n for n, _ in models] + ["ENSEMBLE"]
    for name in order:
        for (_, lab, p, r, f1) in all_rows[name]:
            print(f"{name:9s} {short[lab]:10s} {p:6.3f} {r:7.3f} {f1:6.3f}")
        print("-" * len(header))
    print(f"\nOVERALL ACCURACY  (per-recording = majority vote over "
          f"each test piece's segments, n={n_rec} recordings)")
    print("-" * 44)
    print(f"  {'model':9s} {'per-segment':>12s} {'per-recording':>14s}")
    for name in order:
        print(f"  {name:9s} {accs[name]:>12.3f} {rec_accs[name]:>14.3f}")


if __name__ == "__main__":
    main()
