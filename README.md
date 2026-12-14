# M516 – AI for Real-Time Anomaly Detection in Industrial IoT

M516 Business Project . Student: Satyaam Kumar Attri
 Video: https://youtu.be/FaOBnNolEkE

Unsupervised anomaly detection on the real Skoltech Anomaly Benchmark (SKAB): 34 fault experiments and one fault-free run from a water-circulation pump rig, 8 sensors at 1 Hz. Each experiment is calibrated on its first 300 s, then monitored from second 300 on.

## Project Structure

```
m516-skab-anomaly-detection/
├── Main(4).ipynb                       ← Full analysis notebook
├── streamlit_app.py                    ← Interactive dashboard
├── pipeline.py                         ← Features, detectors, calibrate-then-monitor loop
├── data/                               ← Two SKAB CSV files (GPL-3.0)
│   ├── valve1/
│   │   └── 0.csv                      ← Valve-closing fault experiment 0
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
jupyter notebook "Main (4).ipynb"
```

### 3. Launch the Streamlit Dashboard

```bash
streamlit run streamlit_app.py
```

## Dataset

- **SKAB (Skoltech Anomaly Benchmark):** https://github.com/waico/SKAB
- 46,806 seconds of sensor data at 1 Hz, from 35 files: 34 fault experiments and 1 fault-free run · 8 sensor features
- About 27.9% of all seconds are labelled anomalous (34.9% across the fault experiments only)
- Source: a water circulation test rig with faults introduced on the rig
- This repository holds two files only. The notebook and dashboard expect the full SKAB folders (valve1, valve2, other, anomaly-free), which are available from the source above.

## Models

| Model | F1 | AUC |
|---|---|---|
| Isolation Forest (tuned) | 0.780 | 0.871 |
| PCA reconstruction error | 0.810 | 0.883 |
| Mahalanobis distance | 0.805 | 0.889 |
| Max \|z\| baseline | 0.796 | 0.888 |
| Ensemble (4 detectors) | 0.810 | 0.892 |

These values come from all 33 evaluated experiments. On the 17 held-out experiments, the ensemble reaches AUC 0.901.

## References

- Katser, I.D. and Kozitsin, V.O. (2020) *Skoltech Anomaly Benchmark (SKAB)*. Kaggle. doi:10.34740/KAGGLE/DSV/1693952. Available at: https://github.com/waico/SKAB (Accessed: 12 December 2026).
- Liu, F.T., Ting, K.M. and Zhou, Z.-H. (2008) 'Isolation Forest', in *Proceedings of the 8th IEEE International Conference on Data Mining (ICDM 2008)*. Pisa, Italy: IEEE, pp. 413–422. doi:10.1109/ICDM.2008.17.
- Ledoit, O. and Wolf, M. (2004) 'A well-conditioned estimator for large-dimensional covariance matrices', *Journal of Multivariate Analysis*, 88(2), pp. 365–411. doi:10.1016/S0047-259X(03)00096-4.
- Chandola, V., Banerjee, A. and Kumar, V. (2009) 'Anomaly detection: a survey', *ACM Computing Surveys*, 41(3), article 15. doi:10.1145/1541880.1541882.
- Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825–2830.
