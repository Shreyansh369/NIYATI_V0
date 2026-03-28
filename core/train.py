"""
NIYATI V0 — Training Pipeline
Trains NIYATIClassifier on synthetic CWRU-equivalent dataset and saves model.
Run once before launching the Streamlit app.
"""

import sys, os, pickle, time
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from data_generator import generate_dataset
from pinn_model import NIYATIClassifier


def train_and_save(
    n_samples: int = 150,
    use_pinn:  bool = True,
    model_path: str = "models/niyati_v0_classifier.pkl",
):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    print("=" * 60)
    print("  NIYATI V0 — Training Pipeline")
    print("=" * 60)

    # ── Generate dataset ──────────────────────────────────────────────────────
    print(f"\n[1/4] Generating dataset ({n_samples} samples/class × 4 classes)...")
    t0 = time.time()
    X, y, labels = generate_dataset(n_samples=n_samples, window_size=1024)
    print(f"      Dataset: {X.shape}  |  Classes: {labels}")
    print(f"      Time: {time.time()-t0:.1f}s")

    # ── Split ──────────────────────────────────────────────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[2/4] Train: {len(X_tr)}  |  Test: {len(X_te)}")

    # ── Train ──────────────────────────────────────────────────────────────────
    print(f"\n[3/4] Training NIYATIClassifier (PINN={use_pinn})...")
    t0  = time.time()
    clf = NIYATIClassifier(fs=12000.0, rpm=1797.0, use_pinn=use_pinn)
    clf.fit(X_tr, y_tr)
    print(f"      Training time: {time.time()-t0:.1f}s")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print(f"\n[4/4] Evaluating on test set...")
    y_pred = clf.predict(X_te)
    acc    = accuracy_score(y_te, y_pred)

    print(f"\n  Overall Accuracy: {acc*100:.1f}%\n")
    print(classification_report(y_te, y_pred, target_names=labels))

    cm = confusion_matrix(y_te, y_pred)
    print("  Confusion Matrix:")
    header = "       " + "  ".join(f"{l[:6]:>6}" for l in labels)
    print(header)
    for i, row in enumerate(cm):
        print(f"  {labels[i][:6]:>6} " + "  ".join(f"{v:>6}" for v in row))

    # ── Save ───────────────────────────────────────────────────────────────────
    bundle = {
        "classifier": clf,
        "labels":     labels,
        "accuracy":   acc,
        "n_train":    len(X_tr),
        "n_test":     len(X_te),
    }
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)

    print(f"\n  Model saved → {model_path}")
    print("=" * 60)
    return clf, acc


if __name__ == "__main__":
    train_and_save(n_samples=150, use_pinn=True)
