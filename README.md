# WoundAI – Wound Measurement and Healing Progress Tracker

**WoundAI** is a beginner-friendly educational engineering prototype built for a first-year AI Engineering Learning (EL) project. It analyses wound photographs, estimates wound area and dimensions, tracks changes over time in SQLite, plots interactive healing progress graphs, provides an experimental mathematical healing timeline, and exports PDF reports.

> **Medical Disclaimer:** WoundAI is an educational engineering prototype and is **not** a clinically validated diagnostic or medical decision-making system. It does not diagnose infections or guarantee healing dates.

---

## Features

1. **Dashboard:** Overview metrics (total wounds, total observations, latest area, percentage change), recent analyses, and a healing progress chart.
2. **New Wound Analysis:** Upload JPG/JPEG/PNG images (or test with synthetic sample images), run automatic OpenCV boundary detection, refine manually via ROI or elliptical boundary correction, optionally calibrate with a reference object (`cm`), and save to history.
3. **Healing Progress:** Track area changes over time for any wound ID, compute percentage area reduction, and view an interactive Plotly graph with an experimental linear-trend timeline.
4. **Image Comparison:** Side-by-side Before & After comparison of original photographs, detected boundaries, and percentage area change.
5. **Reports and History:** Generate and download a PDF report (metadata, measurements, chart, images, disclaimer) and manage stored observations.

---

## Technology Stack (Simple & Transparent)

- **Interface:** Streamlit (`app.py`, light healthcare theme)
- **Image Processing (Non-AI):** OpenCV (`src/image_processing.py`) — LAB/HSV color-space thresholding, Gaussian blur, morphological filtering, and contour detection
- **Calculations & Estimation:** NumPy (`src/measurements.py`, `src/estimator.py`) — pixel geometry, calibration scaling, and simple linear regression
- **Image Handling:** Pillow (`PIL`)
- **Interactive Graphs:** Plotly (`src/charts.py`)
- **Storage:** SQLite (`src/database.py`, persisted in `data/woundai.db` & `data/images/`)
- **PDF Reports:** `fpdf2` (`src/report_generator.py`)

---

## Installation & Running Locally

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the application
streamlit run app.py
```

---

## Running Tests

```bash
pytest -v
```
