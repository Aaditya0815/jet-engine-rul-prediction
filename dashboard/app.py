"""Engine health monitoring dashboard.   Run:  streamlit run dashboard/app.py
(run `python main.py` first - the dashboard loads the saved models and results)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_loader import COLUMNS, add_test_rul, last_cycle_of_each_engine, load_dataset  # noqa: E402
from src.evaluation import classification_metrics  # noqa: E402
from src.models import RULPredictor  # noqa: E402
from src.visualization import SENSOR_NAMES  # noqa: E402

st.set_page_config(page_title="Jet Engine Health Monitor", page_icon="✈️", layout="wide")
RESULTS, FIG = ROOT / "results", ROOT / "results" / "figures"


def status(rul):
    if rul <= 15:
        return "CRITICAL", "#d03b3b"
    if rul <= 30:
        return "WARNING", "#ec835a"
    if rul <= 60:
        return "MONITOR", "#fab219"
    return "HEALTHY", "#0ca30c"


@st.cache_resource
def get_model(name, approach):
    return RULPredictor.load(ROOT / "models" / f"{name}_{approach}_gb.joblib")


@st.cache_data
def get_test(name):
    _, test, rul = load_dataset(name, ROOT / "data" / "raw")
    return add_test_rul(test, rul)


def render_engine_trace(engine_df, model_base, model_ca, sensor, has_true_rul=True):
    """Render health KPIs, RUL trajectory, anomalous sensors, and regime-colored sensor trace."""
    pred_base = model_base.predict(engine_df)
    pred_ca = model_ca.predict(engine_df)
    regimes = model_ca.features.regimes(engine_df)

    rul_now = float(pred_ca.iloc[-1])
    label, color = status(rul_now)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted RUL (condition-aware)", f"{rul_now:.0f} cycles")
    c2.metric("Predicted RUL (baseline)", f"{float(pred_base.iloc[-1]):.0f} cycles")
    if has_true_rul and "RUL" in engine_df.columns:
        c3.metric("True RUL (NASA label)", f"{int(engine_df['RUL'].iloc[-1])} cycles")
    else:
        c3.metric("Current Cycle / Regime", f"Cycle {int(engine_df['cycle'].iloc[-1])} · R{int(regimes[-1])}")
    c4.markdown(f"<div style='background:{color};padding:14px;border-radius:10px;text-align:center;"
                f"font-weight:700;color:black'>{label}</div>", unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(10, 3.4))
    if has_true_rul and "RUL" in engine_df.columns:
        ax.plot(engine_df["cycle"], engine_df["RUL"].clip(upper=125), "--", color="gray", label="True RUL (capped at 125)")
    ax.plot(engine_df["cycle"], pred_base, label="Baseline GB")
    ax.plot(engine_df["cycle"], pred_ca, label="Condition-aware GB")
    ax.axhspan(0, 30, color="red", alpha=0.1)
    ax.set_xlabel("Cycle")
    ax.set_ylabel("RUL (cycles)")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    # Top deviating sensors from healthy regime baseline at the latest cycle
    norm_df = model_ca.features.normalized_sensors(engine_df)
    latest_z = norm_df.iloc[-1].sort_values(key=abs, ascending=False).head(5)
    anom = pd.DataFrame({
        "Sensor": [f"{SENSOR_NAMES.get(s, s)} ({s})" for s in latest_z.index],
        "Regime Z-Score": latest_z.values.round(2),
        "Direction": ["Elevated" if v > 0 else "Depressed" for v in latest_z.values],
    })
    col_left, col_right = st.columns([1.4, 1])
    with col_left:
        fig2, ax2 = plt.subplots(figsize=(8, 2.8))
        sc = ax2.scatter(engine_df["cycle"], engine_df[sensor], c=regimes, cmap="tab10", s=16)
        ax2.set_xlabel("Cycle")
        ax2.set_ylabel(f"{SENSOR_NAMES.get(sensor, sensor)} ({sensor})")
        ax2.set_title("Sensor trace colored by detected operating regime")
        st.pyplot(fig2)
        plt.close(fig2)
    with col_right:
        st.markdown("**Top 5 sensors deviating from regime normal (latest cycle)**")
        st.dataframe(anom, hide_index=True, use_container_width=True)


if not (RESULTS / "metrics.csv").exists():
    st.error("No results found. Run `python main.py` first.")
    st.stop()

st.sidebar.title("✈️ Engine Health Monitor")
page = st.sidebar.radio("Page", ["Overview", "Engine Monitoring", "Model Results", "Operating Conditions"])
dataset = st.sidebar.selectbox("Dataset", ["FD001", "FD002", "FD003", "FD004"])
metrics = pd.read_csv(RESULTS / "metrics.csv")

# ------------------------------------------------------------------------------ page 1
if page == "Overview":
    st.title("Condition-Aware ML for Jet Engine Degradation Prediction")
    st.markdown("""
**Problem.** Jet engine sensors change when the engine wears out, but they also change when the flight condition
(altitude, speed, throttle) changes. A normal ML model can confuse the two.

**Approach**
- **Baseline:** raw settings + sensors → Linear / Ridge / Random Forest / Gradient Boosting / Neural Network (MLP)
- **Condition-aware:** K-Means finds the operating regimes → each sensor is normalized within its regime →
  10-cycle rolling mean/std features → same five models
""")
    st.dataframe(pd.read_csv(RESULTS / "dataset_summary.csv"), hide_index=True)

    # Fleet Maintenance Triage for the selected dataset
    pred_path = RESULTS / f"test_predictions_{dataset}.csv"
    if pred_path.exists():
        st.subheader(f"Fleet Maintenance Triage — {dataset} Test Fleet")
        last_preds = last_cycle_of_each_engine(pd.read_csv(pred_path))
        last_preds["Status"] = last_preds["pred_condition_aware"].apply(lambda r: status(r)[0])
        counts = last_preds["Status"].value_counts()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("CRITICAL (≤15)", int(counts.get("CRITICAL", 0)))
        k2.metric("WARNING (16–30)", int(counts.get("WARNING", 0)))
        k3.metric("MONITOR (31–60)", int(counts.get("MONITOR", 0)))
        k4.metric("HEALTHY (>60)", int(counts.get("HEALTHY", 0)))

        urgent = (last_preds.sort_values("pred_condition_aware")
                  [["unit", "cycle", "pred_condition_aware", "pred_baseline", "RUL", "Status"]]
                  .rename(columns={"unit": "Engine", "cycle": "Last Cycle",
                                   "pred_condition_aware": "Pred RUL (CA)",
                                   "pred_baseline": "Pred RUL (Base)", "RUL": "True RUL"})
                  .head(12).round(1))
        st.dataframe(urgent, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------------------ page 2
elif page == "Engine Monitoring":
    st.title("Engine Health Monitoring")
    test = get_test(dataset)
    unit = st.selectbox("Test engine", sorted(test["unit"].unique()))
    engine = test[test["unit"] == unit].sort_values("cycle")
    sensor = st.selectbox("Sensor", ["sensor_11", "sensor_4", "sensor_2", "sensor_3", "sensor_7", "sensor_12",
                                     "sensor_15", "sensor_17", "sensor_20", "sensor_21"])

    render_engine_trace(engine, get_model(dataset, "baseline"), get_model(dataset, "condition_aware"), sensor)
    st.caption("Real NASA test measurements, regime-level anomaly z-scores, and predictions from saved models.")
    st.dataframe(engine[["cycle", "setting_1", "setting_2", "setting_3"]].tail(10), hide_index=True)

    with st.expander("Upload Custom Engine Telemetry CSV (Live Inference)"):
        st.download_button("Download sample engine CSV", engine[COLUMNS].to_csv(index=False),
                           file_name=f"{dataset}_engine_{int(unit)}.csv", mime="text/csv")
        uploaded = st.file_uploader("Upload CSV with NASA C-MAPSS columns (unit, cycle, setting_1..3, sensor_1..21)",
                                    type=["csv"])
        if uploaded is not None:
            custom_df = pd.read_csv(uploaded)
            if set(COLUMNS).issubset(custom_df.columns):
                u0 = custom_df["unit"].iloc[0]
                eng_up = custom_df[custom_df["unit"] == u0].sort_values("cycle")
                render_engine_trace(eng_up, get_model(dataset, "baseline"),
                                    get_model(dataset, "condition_aware"), sensor, has_true_rul=False)
            else:
                st.warning("Uploaded CSV is missing required C-MAPSS columns.")

# ------------------------------------------------------------------------------ page 3
elif page == "Model Results":
    st.title("Model Results (official NASA test set)")
    d = metrics[metrics["dataset"] == dataset]
    st.dataframe(d.round(3), hide_index=True)
    st.image(str(FIG / "model_comparison.png"))
    st.image(str(FIG / f"{dataset}_actual_vs_predicted.png"))

    pred_path = RESULTS / f"test_predictions_{dataset}.csv"
    if pred_path.exists():
        st.subheader("Interactive Maintenance-Alert Threshold Explorer")
        thresh = st.slider("Warning threshold (RUL ≤ cycles)", min_value=15, max_value=60, value=30, step=5)
        last_preds = last_cycle_of_each_engine(pd.read_csv(pred_path))
        rows = []
        for col, name_lbl in [("pred_baseline", "Baseline GB"), ("pred_condition_aware", "Condition-Aware GB")]:
            cm = classification_metrics(last_preds["RUL"], last_preds[col], threshold=thresh)
            rows.append({"Model": name_lbl, "TP": cm["tp"], "FP": cm["fp"], "TN": cm["tn"], "FN (Missed)": cm["fn"],
                         "Sensitivity (Recall)": round(cm["alert_recall"], 3),
                         "Specificity": round(cm["alert_specificity"], 3),
                         "Precision": round(cm["alert_precision"], 3),
                         "False Alarm Rate": round(cm["false_alarm_rate"], 3),
                         "F1": round(cm["alert_f1"], 3)})
        st.dataframe(pd.DataFrame(rows), hide_index=True)

    if (RESULTS / "ablation.csv").exists():
        st.subheader("Ablation Study (Isolating Regime Normalization vs Rolling Features)")
        ab = pd.read_csv(RESULTS / "ablation.csv")
        st.dataframe(ab[ab["dataset"] == dataset].round(3) if dataset in ("FD002", "FD004") else ab.round(3),
                     hide_index=True)
        if (FIG / "ablation.png").exists():
            st.image(str(FIG / "ablation.png"))

    if (RESULTS / "cv_results.csv").exists():
        st.subheader("5-Fold GroupKFold Cross-Validation (Engine-Level)")
        cv = pd.read_csv(RESULTS / "cv_results.csv")
        st.dataframe(cv[cv["dataset"] == dataset].round(3), hide_index=True)

    st.subheader("Cross-condition test")
    st.dataframe(pd.read_csv(RESULTS / "cross_condition.csv").round(2), hide_index=True)
    st.image(str(FIG / "cross_condition.png"))
    st.image(str(FIG / f"{dataset}_feature_importance.png"))

# ------------------------------------------------------------------------------ page 4
elif page == "Operating Conditions":
    st.title("Operating Conditions")
    if dataset in ("FD002", "FD004"):
        st.image(str(FIG / f"{dataset}_operating_conditions.png"))
        st.image(str(FIG / f"{dataset}_regime_effect.png"))
        reg = pd.read_csv(RESULTS / "regime_error.csv")
        st.dataframe(reg[reg["dataset"] == dataset].round(2), hide_index=True)
        st.image(str(FIG / "regime_error.png"))
        if (FIG / f"{dataset}_alert_confusion.png").exists():
            st.image(str(FIG / f"{dataset}_alert_confusion.png"))
    else:
        st.info(f"{dataset} has only one operating condition (K-Means finds 1 regime). Pick FD002 or FD004.")
        if dataset == "FD001":
            st.image(str(FIG / "FD001_sensor_trends.png"))
