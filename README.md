# Calibrate, Then Monitor: Early Fault Detection on the Real SKAB Pump Rig

M516 Business Project (reassessment). Student: Satyaam Kumar Attri
GitHub: [add link] | Video: [add link]

Unsupervised anomaly detection on the real Skoltech Anomaly Benchmark (SKAB): 34 fault experiments and one fault-free run from a water-circulation pump rig, 8 sensors at 1 Hz. Each experiment is calibrated on its first 200 s and then monitored; four detectors (tuned Isolation Forest, PCA reconstruction error, Mahalanobis distance, max |z| rule) and an ensemble of them are compared; the untuned Isolation Forest is kept as a before-tuning reference.

## Run it
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute M516_SKAB_Calibrate_Monitor.ipynb   # full analysis
python tune_if.py                                                             # Isolation Forest grid search (valve1 only)
streamlit run streamlit_app.py                                                # dashboard
```

## Files
- `pipeline.py`: features, detectors, calibrate-then-monitor loop, event metrics
- `tune_if.py`: 48-config Isolation Forest search on valve1, scored on the held-out valve2 and other groups
- `tune_all.py`, `pick.py`, `ens.py`: window / threshold percentile / persistence search on valve1 and the ensemble (run in that order, they write `figures/shared_tuning_grid.csv`)
- `notebook.py` / `M516_SKAB_Calibrate_Monitor.ipynb`: EDA, evaluation and figures
- `streamlit_app.py`: four-page dashboard with an experiment replay
- `make_flow.py`: draws the flow diagram
- `data/`: SKAB CSVs (GPL-3.0, see `data/SKAB_LICENSE_GPL3.txt`; source https://github.com/waico/SKAB)
- `figures/`: figures, per-experiment results and tuning grid
- `M516_SKAB_Business_Project_Report.pdf`: the report

## Data and licence
SKAB is by Katser and Kozitsin (2020) and is released under GPL-3.0.
