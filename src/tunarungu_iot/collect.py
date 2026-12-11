"""Kumpulkan dataset CSV landmark: webcam -> 63 fitur + label (1 baris = 1 gesture).

Pakai: uv run python -m tunarungu_iot.collect --label A --n 50
Target rubrik: >=150 baris total, >=3 label (mis. 50x A + 50x B + 50x C).
Gerakkan tangan perlahan selama collect agar variasi sudut/jarak masuk dataset.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2

from .landmarks import N_FEATURES, create_landmarker, extract_features

HEADER = [f"f{i}" for i in range(N_FEATURES)] + ["label"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="Label gesture, mis. A / B / C")
    ap.add_argument("--n", type=int, default=50, help="Jumlah sampel (default 50)")
    ap.add_argument("--csv", default="data/bisindo_landmarks.csv")
    ap.add_argument(
        "--cam", type=int, default=1
    )  # cam0 laptop ini = IR hitam; cam1 = kamera utama
    ap.add_argument("--interval", type=float, default=0.3, help="Detik antar sampel")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not csv_path.exists() or csv_path.stat().st_size == 0
    f = csv_path.open("a", newline="")
    w = csv.writer(f)
    if is_new:
        w.writerow(HEADER)
        f.flush()  # header aman walau proses dimatikan paksa

    landmarker = create_landmarker()
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit("Webcam tidak terbuka (cek --cam 0/1).")

    got, last = 0, 0.0
    print(f"[collect] label={args.label} target={args.n} (Q = berhenti)")
    while got < args.n:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        feats = extract_features(rgb, landmarker)
        now = time.time()
        if feats is not None and now - last >= args.interval:
            w.writerow(feats + [args.label])
            f.flush()
            got += 1
            last = now
            print(f"  {got}/{args.n}", end="\r")
        cv2.putText(
            frame,
            f"{args.label}: {got}/{args.n}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        cv2.imshow("collect - Q untuk berhenti", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break
    cap.release()
    cv2.destroyAllWindows()
    f.close()
    print(f"\n[collect] tersimpan {got} baris -> {csv_path}")


if __name__ == "__main__":
    main()
