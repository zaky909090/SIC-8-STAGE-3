# AGENTS.md

## Stack
- Python `>=3.12` pinned in `.python-version` (3.12). System `python` is 3.10 — always use `uv run python` (3.12.14) to get the right version.
- `uv` + `uv_build` (`uv_build>=0.12.5,<0.13.0`). No `setuptools`/`poetry`.
- Src layout: `src/tunanetra_iot/__init__.py` — import is `tunanetra_iot` (underscore), package/dist name is `tunanetra-iot` (dash).
- No lint, formatter, typecheck, test, or CI configured yet. No `opencode.json`.

## Commands
```bash
uv sync                  # install / sync .venv
uv run python -m tunanetra_iot.collect --label A --n 50  # kumpul dataset (ulangi B, C)
uv run python -m tunanetra_iot.train                     # train -> models/bisindo_rf.pkl
uv run python -m tunanetra_iot.infer                     # live webcam -> Serial COM7
uv run streamlit run src/tunanetra_iot/dashboard.py      # dashboard
```
Firmware (PlatformIO, `pio` di `~/.platformio/penv/Scripts`, bukan PATH):
```bash
& "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe" run --project-dir firmware
& "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe" run --target upload --upload-port COM7 --project-dir firmware
```
`pio device monitor` tidak jalan di shell non-interaktif — pakai `pyserial` via `uv run python`.
Single-file run: `uv run python src/tunanetra_iot/__init__.py` works but prefer module mode above.

## Repo State
- `README.md` is empty. No commits yet on `master`.
- `firmware/src/main.cpp` = LED actuator (A->D25, B->D26, C->D27 via Serial 115200).
  OLED dihentikan: I2C scanner 3x `No devices` (D21/D22, D18/D19, VIN 5V) = bus mati.
- `src/tunanetra_iot/`: `landmarks.py` (MediaPipe Tasks 63 fitur) + `collect/train/infer/dashboard.py`.
  Deps: mediapipe 1.3.0 (Tasks API, bukan solutions), opencv, sklearn, pandas, streamlit.
  Model HandLandmarker auto-unduh ke `models/` saat pertama jalan.
- `.venv/` is gitignored. `uv` may warn `Failed to hardlink files; falling back to full copy` on this filesystem — harmless.
- ESP32 di `COM7` (FTDI). `data/bisindo_landmarks.csv` + `models/bisindo_rf.pkl` di-commit (deliverable rubrik).

## Study Case Context
- Source of truth for what to build: `Study Case Guideline Stage 3 - SIC 8 + LLM.pdf` (SIC 8 Stage 3 — AI: Crafting Thoughts for Machines).
- Required pipeline: sensor (ESP32) -> CSV dataset (min 150 rows, min 3 labels) -> scikit-learn / Edge Impulse (accuracy/precision/recall/F1 + confusion matrix) -> MQTT/Serial/HTTP -> Streamlit dashboard (real-time data + prediction + 1 chart) -> actuator (LED/buzzer/relay/OLED).
- LLM integration is optional; core ML+IoT must work offline. Do not commit API keys.

## Conventions
- Keep `src/` layout and dash/underscore naming. Add deps to `pyproject.toml` `[project.dependencies]`, not `requirements.txt`.
- Don't invent tooling (ruff/pytest/mypy) until needed — check `pyproject.toml` first.
