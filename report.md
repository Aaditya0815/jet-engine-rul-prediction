# Condition-Aware Machine Learning for Jet Engine Degradation Prediction Under Changing Operating Conditions

**Course:** UML501 — Machine Learning (5th Semester B.Tech, Group 48)  
**Team Members:** Aaditya Sabharwal (`1024230015`, 3W11) & Kanav Kataria (`1024230085`, 3W14)

---

## 1.1 Introduction

Aircraft gas-turbine engines are traditionally maintained on fixed flight-hour schedules, leading to either premature component replacement or unexpected in-service failures. **Predictive maintenance** estimates the **Remaining Useful Life (RUL)** — the number of operational flight cycles remaining before failure — directly from onboard sensor telemetry.

A central challenge in real aviation telemetry is that sensor readings respond to two simultaneous factors:
1. **Physical engine degradation** (slow drift across tens or hundreds of cycles).
2. **Changing operating conditions** (altitude, Mach number, and throttle resolver angle), which cause instantaneous jumps in temperatures, pressures, and shaft speeds that are often an order of magnitude larger than lifetime wear drift.

> **Research Question:** How severely does variation in operating conditions obscure engine degradation signals, and does an unsupervised regime-normalization pipeline improve prediction accuracy and critical-failure recall across linear, regularized, tree-ensemble, and neural models?

**Literature Context & Contribution:**  
NASA's C-MAPSS turbofan simulation benchmark (Saxena et al., 2008) defines four subsets (`FD001`–`FD004`) and an asymmetric prognostic scoring function that penalizes late (over-optimistic) predictions more heavily than early warnings. Following Heimes (2008), a piecewise-linear RUL cap (`125` cycles) models the healthy initial plateau before fault onset. While regime normalization has been combined with deep networks (Pasa et al., 2019; Babu et al., 2016; Zheng et al., 2017; Li et al., 2018), most studies report single-model accuracy without isolating the normalization mechanism. This project provides a **leakage-free controlled comparison** across five UML501 model families, a **four-mode ablation study**, **5-fold engine-level GroupKFold cross-validation**, **safety-alert classification metrics (Confusion Matrix, Sensitivity, Specificity, Precision, F1)**, and an **interactive Streamlit fleet-monitoring application**.

**Objectives:**
1. Build baseline RUL predictors across five model families: Linear Regression, Ridge Regression (L2 regularization), Random Forest, HistGradientBoosting, and Multi-Layer Perceptron (MLP ANN).
2. Quantify how changing operating regimes mask sensor–RUL correlation.
3. Implement a condition-aware pipeline (K-Means regime clustering via silhouette score, per-regime z-score normalization, and per-engine 10-cycle rolling statistics).
4. Isolate regime normalization from rolling features via ablation, validate stability with 5-fold GroupKFold CV, and test cross-condition generalization (`FD002→FD001`, `FD004→FD003`).
5. Deploy a Streamlit dashboard for fleet triage, anomalous-sensor diagnostics, and custom CSV live inference.

---

## 1.2 Methodology

### Dataset Overview
The NASA C-MAPSS benchmark records multivariate flight cycles (`unit`, `cycle`, `setting_1..3`, `sensor_1..21`) with zero missing values. Constant sensors (`nunique < 3` on training data) are removed per subset.

| Subset | Train Engines | Test Engines | Train Rows | Operating Conditions | Fault Modes | K-Means Regimes (Silhouette) | Sensors Used |
|---|---:|---:|---:|---:|---|---|---:|
| FD001 | 100 | 100 | 20,631 | 1 (Sea Level) | 1 (HPC) | 1 (0.359) | 14 |
| FD002 | 260 | 259 | 53,759 | 6 | 1 (HPC) | 6 (0.997) | 19 |
| FD003 | 100 | 100 | 24,720 | 1 (Sea Level) | 2 (HPC + Fan) | 1 (0.367) | 16 |
| FD004 | 249 | 248 | 61,249 | 6 | 2 (HPC + Fan) | 6 (0.997) | 19 |

*(Note: NASA's `readme.txt` transposes FD004 train/test counts as 248/249; actual data files contain 249 train and 248 test engines.)*

### RUL Labeling & Leakage Prevention
* **Training labels:** `RUL = max_cycle(unit) - cycle`, capped at `RUL_CAP = 125` during training and prediction clipping (`[0, 125]`).
* **Test labels:** `RUL = true_rul_at_end + (max_cycle(unit) - cycle)`; official test scoring evaluates the final recorded cycle of each test engine.
* **Strict leakage prevention:** All splits use engine-level separation (`80/20` engine split and `5-fold GroupKFold` grouped by `unit`). `StandardScaler`, `KMeans`, and per-regime `(mean, std)` statistics are fitted strictly on training engines; rolling windows (`window = 10`) are computed per engine (`groupby("unit")`).

### Feature Pipelines & 4-Mode Ablation
To avoid confounding regime normalization with temporal smoothing, four pipelines are defined in `src/preprocessing.py`:
1. **`baseline`:** `[cycle, setting_1..3]` + globally standardized sensors.
2. **`baseline_rolling`:** `baseline` + 10-cycle per-engine rolling mean and rolling std.
3. **`regime_only`:** `KMeans(k in 2..8)` selects `k` by silhouette score (`k=1` if best silhouette `< 0.7`), normalizes each sensor within its assigned regime (`z = (x - μ_r) / σ_r`), and drops raw settings.
4. **`condition_aware` (full proposed):** `regime_only` + 10-cycle rolling mean and rolling std per engine.

### Models & Evaluation Metrics
Five regression architectures from `scikit-learn` are compared: `LinearRegression`, `Ridge(alpha=10.0)`, `RandomForestRegressor` (100 trees, `min_samples_leaf=5`, `max_features=0.5`), `HistGradientBoostingRegressor` (`max_iter=300`, `lr=0.05`, `min_samples_leaf=40`), and `MLPRegressor` (`hidden_layer_sizes=(64, 32)`, early stopping).

Performance is measured via:
* **Regression:** `RMSE` (official uncapped NASA labels), `RMSE_capped` (both true and predicted capped at 125 for fair piecewise evaluation), `MAE`, `R²`, and **NASA asymmetric score** ($\sum e^{-d/13}-1$ for early $d<0$, $\sum e^{d/10}-1$ for dangerous late predictions $d>0$).
* **Maintenance-Alert Classification (`RUL ≤ 30` cycles):** Confusion matrix (`TP, FP, TN, FN`), **Sensitivity (Alert Recall)**, **Specificity**, **Precision**, **F1**, and **False Alarm Rate**.

---

## 1.3 Results & Discussions

### Operating-Condition Separation & Signal Recovery
On `FD002` and `FD004`, K-Means achieves a silhouette score of **0.997** at `k = 6`, cleanly recovering all six flight regimes, while `FD001`/`FD003` score `0.36 < 0.70` and stay `k = 1`. In `FD002`, raw sensor readings jump across six levels every cycle (`|corr|` with RUL = **0.02**); after per-regime z-score normalization, monotonic degradation trends emerge (`|corr|` = **0.41**).

### Official Test Set Comparison (All 5 Models)

| Dataset | Model | Baseline RMSE (Capped) | Cond-Aware RMSE (Capped) | Δ RMSE | Baseline Alert Recall | Cond-Aware Alert Recall |
|---|---|---:|---:|---:|---:|---:|
| FD001 (1 cond) | Linear Regression | 22.46 (21.34) | 22.46 (21.36) | +0.0% | 40.0% | 44.0% |
| FD001 (1 cond) | Ridge Regression | 22.43 (21.32) | 22.44 (21.34) | +0.0% | 40.0% | 44.0% |
| FD001 (1 cond) | Random Forest | 18.26 (17.07) | 19.16 (17.98) | +4.9% | 68.0% | 72.0% |
| FD001 (1 cond) | Gradient Boosting | 19.20 (18.05) | 20.01 (18.79) | +4.2% | 68.0% | 68.0% |
| FD001 (1 cond) | Neural Network (MLP) | 18.01 (16.81) | 20.22 (18.95) | +12.3% | 76.0% | 72.0% |
| **FD002 (6 cond)** | Linear Regression | 31.89 (20.16) | **30.42 (18.42)** | **-4.6%** | 60.7% | **72.1%** |
| **FD002 (6 cond)** | Ridge Regression | 32.02 (20.38) | **30.42 (18.42)** | **-5.0%** | 57.4% | **72.1%** |
| **FD002 (6 cond)** | Random Forest | 28.18 (16.34) | **27.54 (15.74)** | **-2.3%** | 90.2% | **93.4%** |
| **FD002 (6 cond)** | Gradient Boosting | 27.81 (16.29) | **27.32 (15.60)** | **-1.8%** | 93.4% | **93.4%** |
| **FD002 (6 cond)** | Neural Network (MLP) | 29.38 (18.03) | **27.97 (16.24)** | **-4.8%** | 77.0% | **90.2%** |
| FD003 (1 cond) | Linear Regression | 22.57 (21.27) | 22.05 (20.72) | -2.3% | 50.0% | 55.0% |
| FD003 (1 cond) | Ridge Regression | 22.60 (21.31) | 22.08 (20.76) | -2.3% | 50.0% | 55.0% |
| FD003 (1 cond) | Random Forest | 18.92 (17.48) | 19.09 (17.54) | +0.9% | 80.0% | 80.0% |
| FD003 (1 cond) | Gradient Boosting | 17.99 (16.59) | 18.45 (17.02) | +2.5% | 85.0% | 85.0% |
| FD003 (1 cond) | Neural Network (MLP) | 17.08 (15.84) | 18.81 (17.28) | +10.1% | 85.0% | **90.0%** |
| **FD004 (6 cond)** | Linear Regression | 35.24 (24.54) | **32.43 (21.31)** | **-8.0%** | 35.8% | **47.2%** |
| **FD004 (6 cond)** | Ridge Regression | 36.68 (25.94) | **32.43 (21.32)** | **-11.6%** | 20.8% | **47.2%** |
| **FD004 (6 cond)** | Random Forest | 29.03 (17.74) | **28.50 (17.41)** | **-1.8%** | 79.2% | **84.9%** |
| **FD004 (6 cond)** | Gradient Boosting | 28.50 (17.26) | **28.03 (16.97)** | **-1.6%** | 83.0% | **86.8%** |
| **FD004 (6 cond)** | **Neural Network (MLP)** | 32.73 (21.80) | **27.72 (16.66)** | **-15.3%** | 58.5% | **86.8%** |

### Key Findings & Discussion
1. **Condition awareness helps every model family when regimes vary:** On both `FD002` and `FD004`, all 5 models improved in RMSE and `RMSE_capped`. Most notably, **Condition-Aware MLP achieved the best overall FD004 test RMSE (`27.72`, `16.66` capped)**—cutting error by **15.3%**, halving the NASA score (`10,612 → 5,308`), and boosting critical-engine Alert Recall from **58.5% to 86.8%**.
2. **Ablation Study (`results/ablation.csv`) resolves why:** On `FD004` MLP, `Baseline` (`32.73`) → `Baseline + Rolling` (`30.93`) → `Regime Norm Only` (**`28.63`**, Recall `81.1%`) → `Condition-Aware Full` (**`27.72`**, Recall `86.8%`). Regime normalization provides the primary breakthrough for smooth parametric/neural models; for Gradient Boosting, combining regime normalization with rolling smoothing is necessary to outperform baseline (`28.03` vs `28.50`).
3. **5-Fold GroupKFold CV (`results/cv_results.csv`) confirms statistical stability:** Across 5 engine-disjoint folds, Condition-Aware Gradient Boosting reduced mean validation RMSE on `FD002` (`17.02 ± 0.69 → 16.64 ± 0.70`) and `FD004` (`16.46 ± 1.22 → 16.04 ± 1.56`), while Ridge improved by more than 2 standard deviations (`FD002`: `20.43 ± 0.42 → 19.35 ± 0.52`; `FD004`: `21.26 ± 0.79 → 18.86 ± 1.02`).
4. **Safety Alert Evaluation (`RUL ≤ 30`):** False-alarm rates stay low (`≤ 3.1%`), while Condition-Aware GB reduces missed failures on `FD004` (`9 → 7`, `86.8%` Sensitivity, `97.9%` Specificity, `F1 = 0.89`).
5. **Physical Interpretability & Honest Negative Results:** Permutation importance identifies **Ps30 (`sensor_11`, HPC outlet static pressure)** as the top physical wear indicator on `FD002` and `FD004`. On single-condition subsets (`FD001`/`FD003`), expanding to 3× rolling features diluted tree/MLP splits without regime benefit. In cross-condition transfer (`FD002→FD001`: `17.52` vs `19.48`; `FD004→FD003`: `18.41` vs `19.42`), baseline transferred better because `FD002`/`FD004` switch regimes every cycle, whereas `FD001`/`FD003` remain in one regime.

---

## 1.4 Conclusions

This project delivered an end-to-end, leakage-free condition-aware RUL prediction and fleet triage system on NASA C-MAPSS. Unsupervised K-Means regime normalization uncovered hidden wear trends (`FD002` sensor–RUL correlation `0.02 → 0.41`) and improved every tested model family on multi-condition data, achieving **15.3% RMSE reduction** and **+28.3 pp Alert Recall gain** for the Neural Network (MLP) on `FD004` (`27.72` RMSE, `16.66` capped). Future work includes sequence models (LSTM/1D-CNN), continuous-flight N-CMAPSS validation, and conformal prediction intervals.

---

## References
1. Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *PHM 2008*, IEEE.
2. Heimes, F. O. (2008). Recurrent neural networks for remaining useful life estimation. *PHM 2008*, IEEE.
3. Ramasso, E., & Saxena, A. (2014). Performance benchmarking and analysis of prognostic methods for CMAPSS datasets. *IJPHM*, 5(2).
4. Babu, G. S., Zhao, P., & Li, X.-L. (2016). Deep CNN regression for RUL estimation. *DASFAA 2016*, Springer.
5. Zheng, S., et al. (2017). Long short-term memory network for RUL estimation. *IEEE ICPHM 2017*.
6. Li, X., Ding, Q., & Sun, J.-Q. (2018). RUL estimation using deep convolutional neural networks. *Reliability Engineering & System Safety*, 172, 1–11.
7. Pasa, G., Medeiros, I., & Yoneyama, T. (2019). Operating condition-invariant neural network-based prognostics. *PHM Society*, 11(1).
8. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
