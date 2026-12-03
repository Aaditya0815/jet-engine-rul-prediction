"""All project figures. Every plot is drawn from the real data or from saved results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .evaluation import classification_metrics  # noqa: E402

BLUE, ORANGE, GREEN, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#008300", "#e87ba4", "#e34948"]
SENSOR_NAMES = {"sensor_2": "T24", "sensor_3": "T30", "sensor_4": "T50", "sensor_7": "P30", "sensor_8": "Nf",
                "sensor_9": "Nc", "sensor_11": "Ps30", "sensor_12": "phi", "sensor_13": "NRf", "sensor_14": "NRc",
                "sensor_15": "BPR", "sensor_17": "htBleed", "sensor_20": "W31", "sensor_21": "W32"}

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "axes.axisbelow": True, "figure.dpi": 110,
                     "axes.titleweight": "bold", "legend.frameon": False})


def label(sensor):
    return f"{SENSOR_NAMES[sensor]} ({sensor})" if sensor in SENSOR_NAMES else sensor


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def sensor_trends(train, path, sensors=("sensor_2", "sensor_4", "sensor_11", "sensor_15")):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
    for ax, s in zip(axes, sensors):
        for i, u in enumerate([1, 2, 3, 4, 5]):
            e = train[train["unit"] == u]
            ax.plot(e["cycle"], e[s], lw=1, color=COLORS[i], label=f"Engine {u}")
        ax.set_title(label(s))
        ax.set_xlabel("Cycle")
    axes[0].legend(fontsize=7)
    fig.suptitle("FD001: sensor readings drift as the engine degrades", fontweight="bold")
    save(fig, path)


def operating_conditions(train, regimes, path, name):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for r in np.unique(regimes):
        m = regimes == r
        ax.scatter(train.loc[m, "setting_1"], train.loc[m, "setting_2"], s=8, color=COLORS[r % 8],
                   label=f"Regime {r}")
    ax.set_xlabel("setting_1 (altitude, x1000 ft)")
    ax.set_ylabel("setting_2 (Mach number)")
    ax.legend(fontsize=8, markerscale=2)
    ax.set_title(f"{name}: K-Means finds {len(np.unique(regimes))} operating regimes")
    save(fig, path)


def regime_effect(engine, regimes, normalized, sensor, path, name):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for r in np.unique(regimes):
        m = regimes == r
        axes[0].scatter(engine["cycle"][m], engine[sensor][m], s=9, color=COLORS[r % 8], label=f"R{r}")
    axes[0].set_title(f"Raw {label(sensor)}: jumps with the operating regime")
    axes[0].legend(ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    axes[1].scatter(engine["cycle"], normalized, s=7, color="#888888", alpha=0.5, label="normalized per regime")
    axes[1].plot(engine["cycle"], normalized.rolling(10, min_periods=1).mean(), color=ORANGE, lw=2,
                 label="10-cycle rolling mean")
    axes[1].set_title("After regime normalization: degradation trend appears")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("Cycle")
    fig.suptitle(f"{name}, engine {int(engine['unit'].iloc[0])}", fontweight="bold")
    save(fig, path)


def model_comparison(results, path):
    """Grouped bars: test RMSE for each dataset, baseline (hatched) vs condition-aware (solid)."""
    datasets = list(dict.fromkeys(results["dataset"]))
    models = list(dict.fromkeys(results["model"]))
    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    combos = [(m, a) for m in models for a in ["baseline", "condition_aware"]]
    n_bars = len(combos)
    w = 0.82 / n_bars
    for i, (m, a) in enumerate(combos):
        vals = [results[(results.dataset == d) & (results.model == m) & (results.approach == a)]["RMSE"].iloc[0]
                for d in datasets]
        x = np.arange(len(datasets)) + (i - (n_bars - 1) / 2) * w
        ax.bar(x, vals, w * 0.92, color=COLORS[i // 2 % len(COLORS)],
               alpha=1 if a == "condition_aware" else 0.45,
               hatch=None if a == "condition_aware" else "///", edgecolor="white",
               label=f"{m} - {a.replace('_', '-')}")
    ax.set_xticks(range(len(datasets)), datasets)
    ax.set_ylabel("Test RMSE (cycles) - lower is better")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.32)
    ax.legend(ncol=len(models), fontsize=7.5, loc="upper center")
    ax.set_title("Baseline (hatched) vs condition-aware (solid) on the official NASA test set")
    save(fig, path)


def ablation_chart(ablation_df, path):
    """Grouped bars isolating regime normalization vs rolling features on multi-condition subsets."""
    modes = ["baseline", "baseline_rolling", "regime_only", "condition_aware"]
    labels = ["Baseline", "Baseline + Rolling", "Regime Norm Only", "Condition-Aware (Full)"]
    datasets = list(dict.fromkeys(ablation_df["dataset"]))
    models = list(dict.fromkeys(ablation_df["model"]))

    fig, axes = plt.subplots(1, len(datasets), figsize=(6.5 * len(datasets), 4.3), sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    w = 0.19
    for ax, d in zip(axes, datasets):
        sub = ablation_df[ablation_df["dataset"] == d]
        x = np.arange(len(models))
        for i, (mode, lab) in enumerate(zip(modes, labels)):
            vals = [sub[(sub.model == m) & (sub.approach == mode)]["RMSE"].iloc[0] for m in models]
            ax.bar(x + (i - 1.5) * w, vals, w * 0.92, color=COLORS[i], label=lab)
        ax.set_xticks(x, models, fontsize=8.5)
        ax.set_title(f"{d} (6 operating conditions)")
        ax.set_ylabel("Test RMSE (cycles)")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Ablation: isolating regime normalization vs rolling-window features", fontweight="bold")
    save(fig, path)


def alert_confusion_matrix(last_df, path, dataset="FD004", threshold=30):
    """Side-by-side maintenance-alert confusion matrices (RUL <= threshold)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    for ax, (col, title) in zip(axes, [("pred_baseline", "Baseline GB"),
                                       ("pred_condition_aware", "Condition-Aware GB")]):
        m = classification_metrics(last_df["RUL"], last_df[col], threshold)
        mat = np.array([[m["tp"], m["fn"]], [m["fp"], m["tn"]]])
        ax.imshow(mat, cmap="Blues", alpha=0.85)
        ax.grid(False)
        ax.set_xticks([0, 1], [f"Pred Alert\n(≤{threshold})", f"Pred Healthy\n(>{threshold})"])
        ax.set_yticks([0, 1], [f"True Alert\n(≤{threshold})", f"True Healthy\n(>{threshold})"])
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(mat[r, c]), ha="center", va="center", fontsize=14, fontweight="bold",
                        color="white" if mat[r, c] > mat.max() * 0.55 else "black")
        ax.set_title(f"{title}\nRecall={m['alert_recall']:.1%} | FAR={m['false_alarm_rate']:.1%} | F1={m['alert_f1']:.2f}",
                     fontsize=10)
    fig.suptitle(f"{dataset}: Maintenance-Alert Confusion Matrix (RUL ≤ {threshold} cycles)", fontweight="bold")
    save(fig, path)


def actual_vs_predicted(last, path, name):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, (col, title, c) in zip(axes, [("pred_baseline", "Baseline GB", BLUE),
                                          ("pred_condition_aware", "Condition-aware GB", ORANGE)]):
        ax.scatter(last["RUL"], last[col], s=16, color=c, alpha=0.7)
        lim = max(last["RUL"].max(), 130) + 5
        ax.plot([0, lim], [0, lim], "--", color="gray", lw=1)
        rmse = np.sqrt(((last[col] - last["RUL"]) ** 2).mean())
        ax.set_title(f"{title} (RMSE {rmse:.1f})")
        ax.set_xlabel("True RUL")
        ax.set_ylabel("Predicted RUL")
    fig.suptitle(f"{name}: actual vs predicted RUL (last cycle of each test engine)", fontweight="bold")
    save(fig, path)


def engine_health(engine, path, name):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(engine["cycle"], np.minimum(engine["RUL"], 125), "--", color="black", lw=1.5, label="True RUL (capped)")
    ax.plot(engine["cycle"], engine["pred_baseline"], color=BLUE, label="Baseline GB")
    ax.plot(engine["cycle"], engine["pred_condition_aware"], color=ORANGE, label="Condition-aware GB")
    ax.axhspan(0, 30, color="#d03b3b", alpha=0.1)
    ax.text(engine["cycle"].min(), 12, "warning zone (RUL <= 30)", fontsize=8, color="#d03b3b")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("RUL (cycles)")
    ax.legend(fontsize=8)
    ax.set_title(f"{name}: health monitoring of validation engine {int(engine['unit'].iloc[0])}")
    save(fig, path)


def regime_error(df, path):
    fig, ax = plt.subplots(figsize=(9, 4))
    keys = list(dict.fromkeys(zip(df["dataset"], df["regime"])))
    x = np.arange(len(keys))
    for i, (col, c, lab) in enumerate([("rmse_baseline", BLUE, "Baseline GB"),
                                       ("rmse_condition_aware", ORANGE, "Condition-aware GB")]):
        ax.bar(x + (i - 0.5) * 0.38, df[col], 0.36, color=c, label=lab)
    ax.set_xticks(x, [f"{d}\nR{r}" for d, r in keys], fontsize=8)
    ax.set_ylabel("RMSE on validation engines")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
    ax.legend()
    ax.set_title("Error in each operating regime (FD002 and FD004)")
    save(fig, path)


def cross_condition(df, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["rmse_baseline"], 0.38, color=BLUE, label="Baseline GB")
    ax.bar(x + 0.2, df["rmse_condition_aware"], 0.38, color=ORANGE, label="Condition-aware GB")
    ax.set_xticks(x, df["experiment"])
    ax.set_ylabel("Test RMSE on target subset")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
    ax.legend()
    ax.set_title("Cross-condition test: train on 6 conditions, test on 1")
    save(fig, path)


def feature_importance(imp, path, name):
    imp = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([label(f) for f in imp["sensor"]], imp["importance"], color=GREEN)
    ax.set_xlabel("RMSE increase when the sensor is shuffled (cycles)")
    ax.set_title(f"{name}: most important sensors (condition-aware GB)")
    save(fig, path)
