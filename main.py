"""Run the whole project:   python main.py

1. Load FD001-FD004 and create RUL labels
2. Train 5 models x 2 approaches (baseline / condition-aware) on each subset
3. Evaluate on validation engines and on the official NASA test set (regression + alert metrics)
4. Run 5-fold GroupKFold cross-validation across engines
5. Run 4-mode ablation on multi-condition subsets (isolating regime normalization vs rolling features)
6. Cross-condition test: train on a 6-condition subset, test on a 1-condition subset
7. Save models, result tables and figures
"""
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src import visualization as viz
from src.data_loader import CONDITIONS, SETTINGS, add_test_rul, add_train_rul, last_cycle_of_each_engine, load_dataset
from src.evaluation import evaluate
from src.models import MODEL_NAMES, RUL_CAP, RULPredictor

DATASETS = ["FD001", "FD002", "FD003", "FD004"]
APPROACHES = ["baseline", "condition_aware"]
ABLATION_MODES = ["baseline", "baseline_rolling", "regime_only", "condition_aware"]
FIG = "results/figures"


def split_engines(train, val_fraction=0.2, seed=42):
    """Split by ENGINE, not by row: all cycles of one engine go to the same side."""
    units = train["unit"].unique()
    rng = np.random.default_rng(seed)
    val_units = rng.choice(units, size=int(len(units) * val_fraction), replace=False)
    return train[~train["unit"].isin(val_units)], train[train["unit"].isin(val_units)]


def sensor_importance(predictor, data, n_rows=5000, seed=0):
    """Permutation importance per sensor: shuffle a sensor (and its rolling features) and see how much RMSE grows."""
    rng = np.random.default_rng(seed)
    X = predictor.features.transform(data)
    y = np.minimum(data.loc[X.index, "RUL"], RUL_CAP).to_numpy()
    idx = rng.choice(len(X), size=min(n_rows, len(X)), replace=False)
    X, y = X.iloc[idx], y[idx]
    base = np.sqrt(np.mean((predictor.model.predict(X) - y) ** 2))
    rows = []
    for s in predictor.features.sensors + ["cycle"]:
        cols = [c for c in X.columns if c == s or c.startswith(s + "_")]
        Xp = X.copy()
        Xp[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
        rows.append({"sensor": s, "importance": np.sqrt(np.mean((predictor.model.predict(Xp) - y) ** 2)) - base})
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def run_group_cv(train, dataset_name, n_splits=5):
    """5-fold GroupKFold CV by engine unit to measure validation RMSE stability."""
    gkf = GroupKFold(n_splits=n_splits)
    rows = []
    for model_name in ["Ridge Regression", "Gradient Boosting"]:
        for approach in APPROACHES:
            fold_rmses = []
            for tr_idx, va_idx in gkf.split(train, groups=train["unit"]):
                tr_fold, va_fold = train.iloc[tr_idx], train.iloc[va_idx]
                p = RULPredictor(model_name, approach).fit(tr_fold)
                pred = p.predict(va_fold)
                y_val = np.minimum(va_fold["RUL"], RUL_CAP)
                fold_rmses.append(float(np.sqrt(np.mean((pred - y_val) ** 2))))
            rows.append({
                "dataset": dataset_name,
                "approach": approach,
                "model": model_name,
                "cv_rmse_mean": float(np.mean(fold_rmses)),
                "cv_rmse_std": float(np.std(fold_rmses)),
            })
    return rows


def main():
    start = time.time()
    results, regime_rows, summary_rows, cv_rows, ablation_rows, trained = [], [], [], [], [], {}

    for name in DATASETS:
        print(f"\n=== {name} ===")
        train, test, true_rul = load_dataset(name)
        train, test = add_train_rul(train), add_test_rul(test, true_rul)
        tr, va = split_engines(train)

        preds_val, preds_test = {}, {}
        for approach in APPROACHES:
            for model_name in MODEL_NAMES:
                # (a) validation: train on 80% of engines, test on the other 20%
                p = RULPredictor(model_name, approach).fit(tr)
                val_pred = p.predict(va)
                val_rmse = float(np.sqrt(np.mean((val_pred - np.minimum(va["RUL"], RUL_CAP)) ** 2)))

                # (b) final model on all training engines, scored on the official test set
                final = RULPredictor(model_name, approach).fit(train)
                test_pred = final.predict(test)
                last = last_cycle_of_each_engine(test.assign(pred=test_pred))
                m = evaluate(last["RUL"], last["pred"])
                results.append({"dataset": name, "approach": approach, "model": model_name,
                                "val_RMSE": val_rmse, **m})
                print(f"{approach:16s} {model_name:22s} val RMSE {val_rmse:6.2f} | test RMSE {m['RMSE']:6.2f} "
                      f"(capped {m['RMSE_capped']:6.2f}) | Alert Recall {m['alert_recall']:.1%}")

                if model_name == "Gradient Boosting":
                    final.save(f"models/{name}_{approach}_gb.joblib")
                    trained[(name, approach)] = final
                    preds_val[approach], preds_test[approach] = (p, val_pred), test_pred

        ca = trained[(name, "condition_aware")].features
        summary_rows.append({"dataset": name, "train_engines": train["unit"].nunique(),
                             "test_engines": test["unit"].nunique(), "train_rows": len(train),
                             "conditions_in_readme": CONDITIONS[name], "regimes_found_by_kmeans": ca.n_regimes,
                             "best_silhouette": max(ca.silhouette.values()),
                             "sensors_used": len(ca.sensors)})

        # 5-fold GroupKFold CV
        cv_rows.extend(run_group_cv(train, name))

        # 4-mode ablation on multi-condition datasets
        if name in ("FD002", "FD004"):
            for model_name in ["Ridge Regression", "Gradient Boosting", "Neural Network (MLP)"]:
                for mode in ABLATION_MODES:
                    m_ab = RULPredictor(model_name, mode).fit(train)
                    pred_ab = m_ab.predict(test)
                    last_ab = last_cycle_of_each_engine(test.assign(pred=pred_ab))
                    ev_ab = evaluate(last_ab["RUL"], last_ab["pred"])
                    ablation_rows.append({"dataset": name, "model": model_name, "approach": mode, **ev_ab})

        # test predictions for the dashboard
        out = test[["unit", "cycle", "RUL"]].copy()
        out["pred_baseline"] = preds_test["baseline"]
        out["pred_condition_aware"] = preds_test["condition_aware"]
        out.to_csv(f"results/test_predictions_{name}.csv", index=False)
        last = last_cycle_of_each_engine(out)
        viz.actual_vs_predicted(last, f"{FIG}/{name}_actual_vs_predicted.png", name)
        if name in ("FD002", "FD004"):
            viz.alert_confusion_matrix(last, f"{FIG}/{name}_alert_confusion.png", name)

        # validation engine trajectory (complete run-to-failure)
        v = va[["unit", "cycle", "RUL"]].copy()
        v["pred_baseline"] = preds_val["baseline"][1]
        v["pred_condition_aware"] = preds_val["condition_aware"][1]
        viz.engine_health(v[v["unit"] == v["unit"].iloc[0]], f"{FIG}/{name}_engine_health.png", name)

        # error inside each operating regime (only meaningful with several regimes)
        if ca.n_regimes > 1:
            reg = preds_val["condition_aware"][0].features.regimes(va)
            y = np.minimum(va["RUL"], RUL_CAP).to_numpy()
            for r in range(ca.n_regimes):
                mk = reg == r
                regime_rows.append({"dataset": name, "regime": r, "cycles": int(mk.sum()),
                                    "rmse_baseline": np.sqrt(np.mean((v["pred_baseline"].to_numpy()[mk] - y[mk]) ** 2)),
                                    "rmse_condition_aware": np.sqrt(np.mean((v["pred_condition_aware"].to_numpy()[mk] - y[mk]) ** 2))})
            # figures about operating conditions
            regimes_all = ca.regimes(train)
            viz.operating_conditions(train, regimes_all, f"{FIG}/{name}_operating_conditions.png", name)
            eng = train[train["unit"] == 1].sort_values("cycle")
            normed = ca.transform(eng)["sensor_11"]
            viz.regime_effect(eng, ca.regimes(eng), normed, "sensor_11", f"{FIG}/{name}_regime_effect.png", name)
        else:
            viz.sensor_trends(train, f"{FIG}/{name}_sensor_trends.png") if name == "FD001" else None

        imp = sensor_importance(preds_val["condition_aware"][0], va)
        imp.to_csv(f"results/importance_{name}.csv", index=False)
        viz.feature_importance(imp, f"{FIG}/{name}_feature_importance.png", name)

    # ---------------------------------------------------------- cross-condition experiment
    print("\n=== Cross-condition ===")
    res = pd.DataFrame(results)
    cross_rows = []
    for source, target in [("FD002", "FD001"), ("FD004", "FD003")]:
        train_t, test_t, rul_t = load_dataset(target)
        test_t = add_test_rul(test_t, rul_t)
        row = {"experiment": f"{source}→{target}"}
        for approach in APPROACHES:
            pred = trained[(source, approach)].predict(test_t)        # model trained on the SOURCE subset
            last = last_cycle_of_each_engine(test_t.assign(pred=pred))
            row[f"rmse_{approach}"] = evaluate(last["RUL"], last["pred"])["RMSE"]
            row[f"in_domain_rmse_{approach}"] = res[(res.dataset == target) & (res.approach == approach) &
                                                    (res.model == "Gradient Boosting")]["RMSE"].iloc[0]
        cross_rows.append(row)
        print(row)
    cross = pd.DataFrame(cross_rows)

    # ---------------------------------------------------------- save everything
    res.to_csv("results/metrics.csv", index=False)
    cross.to_csv("results/cross_condition.csv", index=False)
    regimes = pd.DataFrame(regime_rows)
    regimes.to_csv("results/regime_error.csv", index=False)
    pd.DataFrame(summary_rows).to_csv("results/dataset_summary.csv", index=False)
    pd.DataFrame(cv_rows).to_csv("results/cv_results.csv", index=False)
    ablation = pd.DataFrame(ablation_rows)
    ablation.to_csv("results/ablation.csv", index=False)

    viz.model_comparison(res, f"{FIG}/model_comparison.png")
    viz.cross_condition(cross, f"{FIG}/cross_condition.png")
    viz.regime_error(regimes, f"{FIG}/regime_error.png")
    viz.ablation_chart(ablation, f"{FIG}/ablation.png")

    print("\nTest RMSE (official NASA labels):")
    print(res.pivot_table(index=["approach", "model"], columns="dataset", values="RMSE").round(2))
    print(f"\nDone in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
