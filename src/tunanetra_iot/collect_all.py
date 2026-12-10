"""Collect semua label dalam satu sesi webcam (countdown pergantian gesture otomatis).

Pakai: uv run python -m tunanetra_iot.collect_all --n 150
Untuk tiap label: window menampilkan countdown 5 detik (ganti gesture),
lalu sampling sampai target tercapai atau timeout per label. Q = berhenti.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import cv2

from .landmarks import N_FEATURES, create_landmarker, extract_features

HEADER = [f"f{i}" for i in range(N_FEATURES)] + ["label"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="*", default=["A", "B", "C", "D", "E"])
    ap.add_argument("--n", type=int, default=150, help="Sampel per label")
    ap.add_argument("--csv", default="data/bisindo_landmarks.csv")
    ap.add_argument(
        "--cam", type=int, default=1
    )  # cam0 laptop ini = IR hitam; cam1 = kamera utama
    ap.add_argument("--interval", type=float, default=0.3)
    ap.add_argument(
        "--countdown", type=float, default=5.0, help="Detik siap-siap per label"
    )
    ap.add_argument(
        "--label-timeout",
        type=float,
        default=240.0,
        help="Maks detik sampling per label",
    )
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

    print(
        f"[collect_all] labels={args.labels} n/label={args.n} (Q = berhenti)",
        flush=True,
    )
    counts: dict[str, int] = {}
    stop = False
    win = "collect_all - Q berhenti"
    for label in args.labels:
        if stop:
            break
        # --- countdown: siapkan gesture berikutnya ---
        t0 = time.time()
        while time.time() - t0 < args.countdown and not stop:
            ok, frame = cap.read()
            if not ok:
                stop = True
                break
            remain = math.ceil(args.countdown - (time.time() - t0))
            cv2.putText(
                frame,
                f"Siapkan gesture {label}: {remain}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 255),
                3,
            )
            cv2.imshow(win, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                stop = True
        # --- sampling sampai target / timeout ---
        got, last = 0, 0.0
        t0 = time.time()
        while got < args.n and time.time() - t0 < args.label_timeout and not stop:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            feats = extract_features(rgb, landmarker)
            now = time.time()
            if feats is not None and now - last >= args.interval:
                w.writerow(feats + [label])
                f.flush()
                got += 1
                last = now
            cv2.putText(
                frame,
                f"{label}: {got}/{args.n} (gerakkan perlahan)",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.imshow(win, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                stop = True
        counts[label] = got
        print(f"[collect_all] {label}: {got}/{args.n} sampel -> {csv_path}", flush=True)

    cap.release()
    cv2.destroyAllWindows()
    f.close()
    print(f"[collect_all] selesai sesi ini: {counts} | total -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
