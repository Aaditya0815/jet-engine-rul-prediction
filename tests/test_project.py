"""Automated tests.  Run:  pytest"""
import math
import runpy
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_loader import add_test_rul, add_train_rul, last_cycle_of_each_engine, load_dataset  # noqa: E402
from src.evaluation import classification_metrics, evaluate, false_alarm_rate, nasa_score  # noqa: E402
from src.models import MODEL_NAMES  # noqa: E402
from src.preprocessing import FeatureBuilder  # noqa: E402
from main import split_engines  # noqa: E402

DATA = ROOT / "data" / "raw"


def test_train_rul():
    df = pd.DataFrame({"unit": [1, 1, 1], "cycle": [1, 2, 3]})
    assert add_train_rul(df)["RUL"].tolist() == [2, 1, 0]


def test_test_rul_matches_nasa_label():
    _, test, rul = load_dataset("FD001", DATA)
    last = last_cycle_of_each_engine(add_test_rul(test, rul))
    assert last["RUL"].tolist() == rul.tolist()


def test_dataset_sizes():
    train, test, rul = load_dataset("FD002", DATA)
    assert train["unit"].nunique() == 260 and test["unit"].nunique() == 259 and len(rul) == 259


def test_engine_split_has_no_overlap():
    train, _, _ = load_dataset("FD001", DATA)
    tr, va = split_engines(train)
    assert set(tr["unit"]).isdisjoint(set(va["unit"]))


def test_kmeans_finds_regimes():
    for name, expected in [("FD001", 1), ("FD002", 6)]:
        train, _, _ = load_dataset(name, DATA)
        assert FeatureBuilder("condition_aware").fit(train).n_regimes == expected


def test_ablation_modes_produce_distinct_feature_sets():
    train, _, _ = load_dataset("FD002", DATA)
    sub = train[train["unit"] <= 5]
    dims = {m: FeatureBuilder(m).fit(sub).transform(sub).shape[1]
            for m in ["baseline", "baseline_rolling", "regime_only", "condition_aware"]}
    assert dims["baseline_rolling"] > dims["baseline"]
    assert dims["condition_aware"] > dims["regime_only"]
    assert dims["baseline"] == dims["regime_only"] + 3   # 3 raw settings only in baseline


def test_rolling_features_do_not_mix_engines():
    train, _, _ = load_dataset("FD001", DATA)
    fb = FeatureBuilder("condition_aware").fit(train)
    X = fb.transform(train)
    first_rows = train.groupby("unit")["cycle"].idxmin()
    assert (X.loc[first_rows, "sensor_2_std"] == 0).all()   # first cycle of every engine has no history


def test_nasa_score():
    assert nasa_score([10], [10]) == 0
    assert math.isclose(nasa_score([20], [30]), math.e - 1)     # 10 cycles late
    assert nasa_score([0], [10]) > nasa_score([10], [0])        # late is punished more than early


def test_false_alarm_rate_and_classification_metrics():
    assert false_alarm_rate([100, 100, 10], [20, 90, 5]) == 0.5
    cm = classification_metrics([10, 20, 100, 100], [15, 40, 20, 90], threshold=30)
    assert (cm["tp"], cm["fn"], cm["fp"], cm["tn"]) == (1, 1, 1, 1)
    assert cm["alert_recall"] == 0.5 and cm["alert_specificity"] == 0.5
    ev = evaluate([10, 20, 150], [15, 25, 125], rul_cap=125)
    assert ev["RMSE_capped"] < ev["RMSE"]


def test_five_models_configured():
    assert "Ridge Regression" in MODEL_NAMES and "Neural Network (MLP)" in MODEL_NAMES


@pytest.mark.skipif(not (ROOT / "models" / "FD001_condition_aware_gb.joblib").exists(), reason="run main.py")
def test_saved_model_predicts():
    from src.models import RULPredictor
    _, test, rul = load_dataset("FD001", DATA)
    m = RULPredictor.load(ROOT / "models" / "FD001_condition_aware_gb.joblib")
    pred = m.predict(test)
    assert len(pred) == len(test) and np.isfinite(pred).all() and pred.between(0, 125).all()


class FakeStreamlit(types.ModuleType):
    """Stand-in for streamlit that records calls, so every dashboard page can be executed in a test."""

    def __init__(self, page):
        super().__init__("streamlit")
        self.page, self.calls, self.sidebar = page, [], self

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append(name)

    def radio(self, label, options, **k):
        return self.page

    def selectbox(self, label, options, **k):
        return list(options)[1] if label == "Dataset" else list(options)[0]   # FD002

    def slider(self, label, min_value=0, max_value=100, value=30, **k):
        return value

    def file_uploader(self, *a, **k):
        return None

    def expander(self, *a, **k):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def columns(self, n):
        n_cols = len(n) if isinstance(n, (list, tuple)) else n
        return [self] * n_cols

    def cache_resource(self, f):
        return f

    cache_data = cache_resource

    def stop(self):
        raise SystemExit


@pytest.mark.skipif(not (ROOT / "results" / "metrics.csv").exists(), reason="run main.py")
@pytest.mark.parametrize("page", ["Overview", "Engine Monitoring", "Model Results", "Operating Conditions"])
def test_dashboard_pages_run(page, monkeypatch):
    fake = FakeStreamlit(page)
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    runpy.run_path(str(ROOT / "dashboard" / "app.py"))
    assert "error" not in fake.calls and "title" in fake.calls
