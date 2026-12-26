# WoundAI - Wound Measurement & Healing Progress Tracker

Hi! This is our 1st-year AI Engineering Learning (EL) project.  
**WoundAI** is a simple Python + Streamlit web app that takes a photo of a wound (either uploaded or from a live camera), detects the wound boundary using OpenCV, measures its area and redness separately, and tracks how those numbers change over multiple dates.

> **Important Note:** This is a college engineering prototype built for learning purposes. It is **not** a medical or clinical tool, it does not diagnose infections, and any healing dates shown are just basic math estimates.

---

## Why we built it this way

Instead of using heavy deep learning models or paid APIs, we kept the project simple and easy to understand and explain:
- **OpenCV (`src/image_processing.py`)** handles the image processing (lighting normalization, LAB/HSV color contrast, GrabCut boundary cleanup, and checking that the wound is actually on skin).
- **NumPy (`src/measurements.py`, `src/estimator.py`)** handles pixel-to-cm calibration, the 0–100 redness score, percentage changes, and a simple linear-trend healing estimator.
- **SQLite (`src/database.py`)** saves all observations locally in `data/woundai.db` so data doesn't disappear when you restart the app.
- **Plotly & fpdf2 (`src/charts.py`, `src/report_generator.py`)** make the interactive area/redness graphs and downloadable PDF reports.

---

## What the app can do

1. **Dashboard:** Shows total wounds, total saved observations, latest area, and recent analyses.
2. **New Wound Analysis:**
   - Choose between **Upload Wound Image**, **Open Live Camera**, or a **Synthetic Sample** for testing.
   - Automatically detects the wound on skin (or shows an error if no wound on skin is found).
   - Lets you switch to **Manual Boundary Correction** if the automatic outline needs adjustment.
   - Optional reference-object calibration (`cm`) to convert `px²` into `cm²`.
   - Calculates **Wound Area** and **Redness Score (0–100)** separately, plus a **Monitoring Status**.
3. **Healing Progress:**
   - Plots **Area vs Time** and **Redness vs Time** graphs.
   - Shows a natural-language summary comparing the latest observation with the previous one, along with **Recommended Care and Next Steps** (general educational info only).
   - Runs a simple linear-trend healing estimator (handles 1, 2, or 3+ observations without inventing dates when the wound isn't shrinking).
4. **Image Comparison:** Compare Before & After photos side by side (either from saved history or by uploading two photos directly).
5. **Reports and History:** Download a PDF summary report and view/delete saved records.

---

## Project Files

```text
├── app.py                  # Main Streamlit app (5 navigation tabs)
├── src/
│   ├── image_processing.py # OpenCV segmentation, skin check, & redness score
│   ├── measurements.py     # Area/perimeter/dimensions, monitoring status, care tips
│   ├── estimator.py        # Simple linear regression healing estimator (Cases A/B/C)
│   ├── charts.py           # Plotly area & redness graphs + chart image for PDF
│   ├── database.py         # SQLite storage & safe schema migration
│   ├── report_generator.py # Generates downloadable PDF reports
│   └── sample_data.py      # Creates synthetic demo wound data
├── tests/
│   └── test_woundai.py     # Unit tests (17 tests)
├── requirements.txt
└── README.md
```

---

## How to run it locally

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate

# 2. Install the required libraries
pip install -r requirements.txt

# 3. Start the Streamlit app
streamlit run app.py
```

To run the unit tests:

```bash
python -m pytest -v
```

---

## Known Limitations

- Automatic segmentation uses classical OpenCV color/contrast rules, not a trained medical neural network, so very pale wounds or harsh shadows/glare can still reduce accuracy (use **Manual Boundary Correction** in those cases).
- Physical `cm²` measurements depend on accurate reference-object calibration in the same plane as the wound.
- The synthetic sample images included in the app are generated with code for demonstration only and are not real patient photos.
