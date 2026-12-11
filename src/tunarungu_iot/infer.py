"""Live prediction: webcam -> model -> teks + kirim label ke ESP32 via Serial.

Pakai: uv run python -m tunarungu_iot.infer [--port COM7] [--no-serial]
Stabilisasi: majority vote 5 frame + ambang confidence 0.6.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque

import cv2
import joblib

from .landmarks import create_landmarker, extract_features


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/bisindo_rf.pkl")
    ap.add_argument("--port", default="COM7")
    ap.add_argument("--no-serial", action="store_true")
    ap.add_argument(
        "--cam", type=int, default=1
    )  # cam0 laptop ini = IR hitam; cam1 = kamera utama
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    scaler, clf = bundle["scaler"], bundle["model"]
    print(f"[infer] label: {bundle['labels']}")
    ser = None
    if not args.no_serial:
        import serial

        ser = serial.Serial(args.port, 115200, timeout=1)
        print(f"[infer] serial -> {args.port} (LED A/B/C)")

    landmarker = create_landmarker()
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit("Webcam tidak terbuka (cek --cam 0/1).")
    votes: deque = deque(maxlen=5)
    last_sent = ""
    print("[infer] Q = berhenti")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        feats = extract_features(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), landmarker)
        text = "no-hand"
        if feats is not None:
            proba = clf.predict_proba(scaler.transform([feats]))[0]
            i = int(proba.argmax())
            label, conf = str(clf.classes_[i]), float(proba[i])
            votes.append(label if conf >= 0.6 else "?")
            smooth = Counter(votes).most_common(1)[0][0]
            text = f"{smooth} ({conf:.2f})"
            if ser is not None and smooth != last_sent and smooth != "?":
                ser.write((smooth[0].upper() + "\n").encode())  # A/B/C -> LED
                last_sent = smooth
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("infer - Q untuk berhenti", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break
    cap.release()
    cv2.destroyAllWindows()
    if ser is not None:
        ser.close()


if __name__ == "__main__":
    main()
