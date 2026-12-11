"""Training scikit-learn: CSV landmark -> RandomForest -> model.pkl + metrics.json.

Pakai: uv run python -m tunarungu_iot.train
Wajib rubrik: accuracy, precision, recall/F1, confusion matrix (dicetak).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = [f"f{i}" for i in range(63)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/bisindo_landmarks.csv")
    ap.add_argument("--out", default="models/bisindo_rf.pkl")
    ap.add_argument("--metrics", default="models/metrics.json")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    n0 = len(df)
    df = df.dropna(subset=FEATURES + ["label"]).reset_index(drop=True)
    print(f"[train] clean: {n0} -> {len(df)} baris (dropna NaN)")
    print(f"[train] {len(df)} baris, label: {df['label'].value_counts().to_dict()}")
    if len(df) < 150:
        print(f"[train] WARNING rubrik minta >=150 baris (sekarang {len(df)}).")
    if df["label"].nunique() < 3:
        print(
            f"[train] WARNING rubrik minta >=3 label (sekarang {df['label'].nunique()})."
        )

    X = df[FEATURES].to_numpy()
    y = df["label"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(scaler.fit_transform(Xtr), ytr)
    pred = clf.predict(scaler.transform(Xte))

    acc = accuracy_score(yte, pred)
    metrics = {
        "accuracy": acc,
        "precision_macro": precision_score(yte, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(yte, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(yte, pred, average="macro", zero_division=0),
        "labels": sorted(yte.tolist() and list(map(str, clf.classes_))),
        "n_train": len(Xtr),
        "n_test": len(Xte),
        "classes": [str(c) for c in clf.classes_],
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
        "classification_report": classification_report(
            yte, pred, output_dict=True, zero_division=0
        ),
    }
    print(f"accuracy : {acc:.4f}")
    print(
        f"precision: {metrics['precision_macro']:.4f} | "
        f"recall: {metrics['recall_macro']:.4f} | f1: {metrics['f1_macro']:.4f}"
    )
    print("--- classification_report ---")
    print(classification_report(yte, pred, zero_division=0))
    print("--- confusion_matrix [baris=aktual, kolom=prediksi] ---")
    print(clf.classes_)
    print(confusion_matrix(yte, pred))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"scaler": scaler, "model": clf, "labels": [str(c) for c in clf.classes_]}, out
    )
    Path(args.metrics).write_text(json.dumps(metrics, indent=2))
    print(f"[train] model -> {out} | metrics -> {args.metrics}")


if __name__ == "__main__":
    main()
