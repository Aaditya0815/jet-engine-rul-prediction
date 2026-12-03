# Condition-Aware ML for Jet Engine Degradation Prediction (NASA C-MAPSS)

<p align="center">
  <img src="https://github.com/Aaditya0815/jet-engine-rul-prediction/actions/workflows/tests.yml/badge.svg" alt="Tests" />
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Benchmark-NASA_C--MAPSS_(FD001--FD004)-0B3D91" alt="NASA C-MAPSS" />
</p>

An end-to-end, **leakage-free predictive maintenance pipeline** estimating the **Remaining Useful Life (RUL)** of aircraft turbofan engines on the **NASA C-MAPSS** benchmark (`FD001`–`FD004`). It pairs unsupervised **K-Means operating-regime clustering** and **per-regime z-score normalization** with 10-cycle per-engine rolling telemetry statistics across **five model families**, a **four-mode ablation study**, **5-fold engine-level `GroupKFold` cross-validation**, **safety-alert classification metrics (`RUL ≤ 30`)**, and an interactive **Streamlit fleet triage dashboard**.

Developed at Thapar Institute of Engineering & Technology (TIET), Patiala (UML501: Machine Learning).

| Operating-Regime Signal Recovery (`FD004`) | Multi-Model Test Comparison (`FD001`–`FD004`) |
| :---: | :---: |
| ![FD004 Regime Effect](results/figures/FD004_regime_effect.png) | ![Model Comparison](results/figures/model_comparison.png) |

---

## Problem & Pipeline Architecture

In real aviation telemetry, onboard sensor readings jump dramatically across flight regimes (altitude, Mach number, throttle resolver angle) — often by an order of magnitude more than lifetime physical wear. Standard global scaling lets operating-condition shifts drown out degradation trends (on `FD002`, raw sensor–RUL correlation is `|r| = 0.02`).

```text
NASA C-MAPSS Telemetry (unit, cycle, setting_1..3, sensor_1..21)
        |
        v
[Engine-Disjoint Split / 5-Fold GroupKFold] -> Drop Constant Sensors (fit on train only)
        |
        v
[K-Means Regime Clustering (k in 2..8, silhouette >= 0.70 gate)]
        |   -> FD002 / FD004: k = 6 regimes recovered (silhouette = 0.997)
        |   -> FD001 / FD003: stays k = 1 (single sea-level regime)
        v
[Per-Regime Z-Score Normalization: z = (x - mu_r) / sigma_r] -> |corr(sensor, RUL)|: 0.02 -> 0.41
        |
        v
[10-Cycle Per-Engine Rolling Mean & Std] -> 5 Models (Linear, Ridge, RF, HistGB, MLP)
        |
        +--> Regression Evaluation (RMSE, Capped RMSE, MAE, R^2, NASA Asymmetric Score)
        +--> Safety Alert Evaluation (RUL <= 30 cycles: Sensitivity, Specificity, F1, FAR)
        +--> Interactive Streamlit Fleet Triage & Live CSV Inference Dashboard
```

---

## Key Experimental Results

All scalers, K-Means clusters, and per-regime statistics are fitted strictly on training engines (`RUL_CAP = 125`), preventing any engine-level leakage.

### 1. Multi-Condition Official Test Set Highlights (`FD002` & `FD004` — 6 Operating Conditions)

| Dataset | Model | Baseline RMSE (Capped) | Cond-Aware RMSE (Capped) | Δ RMSE | Baseline Alert Recall | Cond-Aware Alert Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FD002** (6 cond, 1 fault) | Ridge Regression | 32.02 (20.38) | **30.42 (18.42)** | **-5.0%** | 57.4% | **72.1%** |
| **FD002** (6 cond, 1 fault) | Random Forest | 28.18 (16.34) | **27.54 (15.74)** | **-2.3%** | 90.2% | **93.4%** |
| **FD002** (6 cond, 1 fault) | Gradient Boosting | 27.81 (16.29) | **27.32 (15.60)** | **-1.8%** | 93.4% | **93.4%** |
| **FD002** (6 cond, 1 fault) | Neural Network (MLP) | 29.38 (18.03) | **27.97 (16.24)** | **-4.8%** | 77.0% | **90.2%** |
| **FD004** (6 cond, 2 faults) | Ridge Regression | 36.68 (25.94) | **32.43 (21.32)** | **-11.6%** | 20.8% | **47.2%** |
| **FD004** (6 cond, 2 faults) | Random Forest | 29.03 (17.74) | **28.50 (17.41)** | **-1.8%** | 79.2% | **84.9%** |
| **FD004** (6 cond, 2 faults) | Gradient Boosting | 28.50 (17.26) | **28.03 (16.97)** | **-1.6%** | 83.0% | **86.8%** |
| **FD004** (6 cond, 2 faults) | **Neural Network (MLP)** | 32.73 (21.80) | **27.72 (16.66)** | **-15.3%** | 58.5% | **86.8%** |

* **Headline gain (`FD004` MLP):** Cuts test RMSE by **15.3%** (`32.73 → 27.72`, `16.66` capped), halves the NASA asymmetric prognostic score (`10,612 → 5,308`), and boosts critical-engine Alert Recall (`RUL ≤ 30`) by **+28.3 pp** (`58.5% → 86.8%`) while keeping False Alarm Rate `≤ 3.1%`.
* **4-Mode Ablation (`results/ablation.csv`):** Isolates regime normalization from rolling smoothing — on `FD004` MLP, `Baseline (32.73)` → `Baseline + Rolling (30.93)` → `Regime Norm Only (28.63)` → `Condition-Aware Full (27.72)`.
* **Physical Interpretability & Honest Negative Results:** Permutation importance identifies **`Ps30` (`sensor_11`, HPC outlet static pressure)** as the primary wear indicator. On single-condition subsets (`FD001`/`FD003`) and cross-condition transfer (`FD002→FD001`), the report documents where rolling feature expansion does not outperform baseline.

| 4-Mode Feature Ablation Study | `FD004` Safety-Alert Confusion Matrix (`RUL ≤ 30`) |
| :---: | :---: |
| ![Ablation Study](results/figures/ablation.png) | ![FD004 Alert Confusion](results/figures/FD004_alert_confusion.png) |

---

## Repository Structure

```text
jet-engine-rul-prediction/
├── main.py                              # Trains all 5 models + 4-mode ablation + 5-fold CV + cross-condition test
├── src/
│   ├── data_loader.py                   # NASA C-MAPSS loader & piecewise RUL labeling
│   ├── preprocessing.py                 # Leakage-free FeatureBuilder (K-Means regime norm + 10-cycle rolling)
│   ├── models.py                        # Linear, Ridge, RandomForest, HistGradientBoosting, MLP wrappers
│   ├── evaluation.py                    # RMSE, Capped RMSE, NASA asymmetric score, safety alert metrics
│   └── visualization.py                 # Publication figure suite generator
├── dashboard/
│   └── app.py                           # Streamlit Fleet Triage, Engine Health, CSV Inference & Regime Explorer
├── notebooks/
│   └── data_exploration.ipynb           # Executed EDA notebook with saved outputs
├── tests/
│   └── test_project.py                  # 15 automated pytest tests (leakage, regimes, NASA score, dashboard)
├── data/raw/                            # NASA C-MAPSS benchmark files (FD001–FD004)
├── models/                              # Saved baseline & condition-aware Gradient Boosting models (.joblib)
├── results/                             # CSV experiment logs, test predictions & 23 figures
├── docs/
│   ├── Jet_Engine_RUL_Report.pdf        # Full project submission report (PDF)
│   └── Jet_Engine_RUL_Presentation.pptx # Project slide deck
├── report.md                            # Complete structured technical report
└── make_slides.py                       # Programmatic slide generator from saved CSV/figures
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run all 15 automated unit & leakage-prevention tests
python -m pytest -v

# 2. Launch the interactive Streamlit fleet triage & live inference dashboard
streamlit run dashboard/app.py

# 3. Reproduce full training, 4-mode ablation, 5-fold GroupKFold CV & plots
python main.py
```

---

## Contributors

* **Aaditya Sabharwal** — Pipeline architecture, regime-clustering normalization, ablation & CV evaluation, Streamlit dashboard, automated test suite
* **Kanav Kataria** — Modeling, analysis, documentation, and presentation

---

## License

Released under the [MIT License](LICENSE). Dataset: NASA C-MAPSS Turbofan Engine Degradation Simulation (Saxena et al., PHM 2008).
