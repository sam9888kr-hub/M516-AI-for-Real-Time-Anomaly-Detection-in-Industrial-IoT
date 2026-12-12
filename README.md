# M516 – AI for Real-Time Anomaly Detection in Industrial IoT

M516 Business Project . Student: Satyaam Kumar Attri
GitHub: [add link] | Video: [add link]

Unsupervised anomaly detection on the real Skoltech Anomaly Benchmark (SKAB): 34 fault experiments and one fault-free run from a water-circulation pump rig, 8 sensors at 1 Hz. Each experiment is calibrated on its first 300 s, then monitored from second 300 on.

## Project Structure

```
m516-skab-anomaly-detection/
├── M516_SKAB_Calibrate_Monitor.ipynb   ← Full analysis notebook
├── streamlit_app.py                    ← Interactive dashboard
├── pipeline.py                         ← Features, detectors, calibrate-then-monitor loop
├── tune_if.py                          ← Isolation Forest grid search (valve1)
├── tune_all.py, pick.py, ens.py        ← Window, threshold and persistence search; ensemble
├── notebook.py                         ← Notebook source script
├── make_flow.py                        ← Draws the flow diagram
├── data/                               ← SKAB CSV files (GPL-3.0)
│   ├── valve1/                         ← 16 experiments (0–15), valve-closing faults
│   ├── valve2/                         ← 4 experiments (0–3), valve-closing faults
│   ├── other/                          ← 14 experiments (1–14), other faults
│   └── anomaly-free/
│       └── anomaly-free.csv            ← Fault-free run
├── figures/                            ← All generated plots, result CSVs and summary_stats.json
├── requirements.txt                    ← Python dependencies
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Jupyter Notebook

```bash
jupyter notebook M516_SKAB_Calibrate_Monitor.ipynb
```

### 3. Launch the Streamlit Dashboard

```bash
streamlit run streamlit_app.py
```

## Data

The SKAB data is by Katser and Kozitsin (2020) and is released under GPL-3.0 (see `data/SKAB_LICENSE_GPL3.txt`). Source: https://github.com/waico/SKAB
