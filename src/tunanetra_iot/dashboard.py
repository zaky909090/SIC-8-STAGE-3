"""Dashboard Streamlit: feed kamera + teks prediksi + chart confidence + history.

Pakai: uv run streamlit run src/tunanetra_iot/dashboard.py
Wajib rubrik G: data real-time, hasil prediksi, >=1 chart, jalan tanpa MQTT
(mode Simulasi untuk demo tanpa ESP32).
"""

from __future__ import annotations

import json
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import streamlit as st

from tunanetra_iot.landmarks import create_landmarker, extract_features

st.set_page_config(page_title="Tunanetra BISINDO", layout="wide")
st.title("Tunanetra — Penerjemah BISINDO ke Teks")

with st.sidebar:
    st.header("Sumber")
    mode = st.radio("Mode", ["Simulasi (tanpa ESP32)", "Live Serial ESP32"])
    port = st.text_input("Port Serial", "COM7")
    model_path = st.text_input("Model", "models/bisindo_rf.pkl")

# --- muat model (atau mode unduh) ---
bundle_p = Path(model_path)
if not bundle_p.exists():
    st.warning(
        "Model belum ada. Jalankan collect (150 baris) lalu train dulu:\n"
        "`uv run python -m tunanetra_iot.collect --label A --n 50` (ulangi B, C)\n"
        "`uv run python -m tunanetra_iot.train`"
    )
    st.stop()
bundle = joblib.load(bundle_p)
scaler, clf = bundle["scaler"], bundle["model"]
mets = (
    json.loads(Path("models/metrics.json").read_text())
    if Path("models/metrics.json").exists()
    else {}
)

c1, c2 = st.columns(4)[:2]
with c1:
    st.metric("Accuracy", f"{mets.get('accuracy', 0):.2%}" if mets else "-")
with c2:
    st.metric("F1 macro", f"{mets.get('f1_macro', 0):.3f}" if mets else "-")

ser = None
if mode.startswith("Live"):
    import serial

    try:
        ser = serial.Serial(port, 115200, timeout=1)
        st.success(f"Serial {port} terbuka")
    except Exception as e:
        st.error(f"Serial gagal: {e} (pakai mode Simulasi untuk demo)")

feed, txt = st.empty(), st.empty()
conf_chart, hist_tbl = st.empty(), st.empty()
conf_hist: deque = deque(maxlen=60)
history: list = []
votes: deque = deque(maxlen=5)  # majority vote, sama seperti infer.py
last_sent = ""  # Serial hanya dikirim saat label berubah (anti spam kedip)
typed_text = ""  # huruf stabil terkumpul -> output teks utama

landmarker = create_landmarker()
cap = cv2.VideoCapture(1)  # cam1: kamera utama laptop ini (cam0 = IR hitam)
if not cap.isOpened():
    st.error("Webcam tidak terbuka.")
    st.stop()

stop = st.button("Stop")
while not stop:
    ok, frame = cap.read()
    if not ok:
        break
    feats = extract_features(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), landmarker)
    label, conf = "-", 0.0
    if feats is not None:
        proba = clf.predict_proba(scaler.transform([feats]))[0]
        i = int(proba.argmax())
        raw, conf = str(clf.classes_[i]), float(proba[i])
        conf_hist.append(conf)
        votes.append(raw if conf >= 0.6 else "?")
        label = Counter(votes).most_common(1)[0][0]
        if label != "?" and label != last_sent:
            typed_text += label
            last_sent = label
            if ser is not None:
                try:
                    ser.write((label[0].upper() + "\n").encode())
                except Exception:
                    pass
    if feats is not None:
        history.append(
            {
                "waktu": time.strftime("%H:%M:%S"),
                "prediksi": label,
                "confidence": round(conf, 3),
            }
        )
        history = history[-20:]
    feed.image(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        channels="RGB",
        caption="Kamera real-time",
        use_container_width=True,
    )
    txt.markdown(
        f"# Prediksi: **{label}**  ({conf:.0%})\n\n"
        f"### Teks terkumpul: {typed_text or '-'}"
    )
    if conf_hist:
        conf_chart.line_chart(list(conf_hist))
    if history:
        hist_tbl.table(history[-10:])
cap.release()
if ser is not None:
    ser.close()
