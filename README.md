# BisindoLens — Penerjemah BISINDO ke Teks (SIC 8 Stage 3)

Webcam membaca gesture alfabet BISINDO (A–E) sebagai 63 fitur landmark MediaPipe,
diprediksi Random Forest, ditampilkan sebagai teks di dashboard Streamlit,
dan direspons LED ESP32 via Serial (A=1 … E=5 kedip, pin D18).

Dataset: `data/bisindo_landmarks.csv` — 500 baris (A–E × 100), 63 fitur + label.
Model: `models/bisindo_rf.pkl` (accuracy 0,9500 — detail di `models/metrics.json`).

## Menjalankan

```bash
uv sync
uv run streamlit run src/tunarungu_iot/dashboard.py   # http://localhost:8501 — pilih Live Serial ESP32 (COM7)
uv run python -m tunarungu_iot.infer                  # alternatif: window kamera + LED (Q berhenti)
uv run python -m tunarungu_iot.train                  # opsional: latih ulang dari dataset
uv run python -m tunarungu_iot.collect_all --n 100    # opsional: kumpul dataset ulang
# firmware: upload via PlatformIO dari folder firmware/ (port COM7)
```

## Struktur

```
data/bisindo_landmarks.csv   # dataset 500 baris
src/tunarungu_iot/           # landmarks, collect, train, infer, dashboard
models/                      # bisindo_rf.pkl + metrics.json
firmware/src/main.cpp        # aktuator LED ESP32
docs/foto_rangkaian.jpg      # foto hardware
```

## Catatan

- ESP32 di COM7 (115200 baud); webcam laptop ini di index 1 (index 0 = IR hitam).
- Model MediaPipe terunduh otomatis ke `models/` pada pertama kali jalan.
