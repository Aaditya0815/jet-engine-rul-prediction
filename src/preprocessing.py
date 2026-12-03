"""Feature preparation for baseline, ablation, and condition-aware approaches.

Modes:
    baseline:         cycle + 3 raw settings + globally scaled sensors
    baseline_rolling: baseline + 10-cycle rolling mean and std per engine
    regime_only:      cycle + K-Means regime-normalized sensors (no rolling features)
    condition_aware:  regime_only + 10-cycle rolling mean and std per engine

Everything is FITTED ON THE TRAINING DATA ONLY, then applied unchanged to test data.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .data_loader import SENSORS, SETTINGS

ROLLING_WINDOW = 10

MODE_CONFIG = {
    "baseline": {"use_regimes": False, "use_rolling": False},
    "baseline_rolling": {"use_regimes": False, "use_rolling": True},
    "regime_only": {"use_regimes": True, "use_rolling": False},
    "condition_aware": {"use_regimes": True, "use_rolling": True},
}


def useful_sensors(train):
    """Drop sensors that are constant in the training data (fewer than 3 distinct values) -
    they carry no information about degradation."""
    return [s for s in SENSORS if train[s].nunique() >= 3]


def choose_number_of_regimes(settings, max_k=8, seed=42):
    """Try k = 2..8 and keep the k with the best silhouette score.
    If no k gives well-separated clusters (score < 0.7), there is only one operating condition."""
    sample = settings.sample(min(4000, len(settings)), random_state=seed)
    scores = {}
    for k in range(2, max_k + 1):
        labels = KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(sample)
        scores[k] = silhouette_score(sample, labels)
    best_k = max(scores, key=scores.get)
    return (best_k if scores[best_k] >= 0.7 else 1), scores


class FeatureBuilder:
    """Builds model features for any mode in MODE_CONFIG."""

    def __init__(self, mode):
        if mode not in MODE_CONFIG:
            raise ValueError(f"Unknown mode '{mode}'. Expected one of {list(MODE_CONFIG)}")
        self.mode = mode

    @property
    def use_regimes(self):
        return MODE_CONFIG[self.mode]["use_regimes"]

    @property
    def use_rolling(self):
        return MODE_CONFIG[self.mode]["use_rolling"]

    # ---------------------------------------------------------------- fit on training data
    def fit(self, train):
        self.sensors = useful_sensors(train)
        if not self.use_regimes:
            self.scaler = StandardScaler().fit(train[self.sensors])
            self.n_regimes = 1
            return self

        # condition-aware: 1) operating regimes
        self.settings_scaler = StandardScaler().fit(train[SETTINGS])
        z = pd.DataFrame(self.settings_scaler.transform(train[SETTINGS]), columns=SETTINGS)
        self.n_regimes, self.silhouette = choose_number_of_regimes(z)
        self.kmeans = KMeans(n_clusters=self.n_regimes, n_init=10, random_state=42).fit(z)
        regimes = self.kmeans.labels_

        # 2) mean and std of every sensor inside every regime
        self.stats = {}
        for r in range(self.n_regimes):
            rows = train.loc[regimes == r, self.sensors]
            self.stats[r] = (rows.mean(), rows.std().replace(0, 1).fillna(1))
        return self

    def regimes(self, df):
        if not self.use_regimes:
            return np.zeros(len(df), dtype=int)
        z = pd.DataFrame(self.settings_scaler.transform(df[SETTINGS]), columns=SETTINGS)
        return self.kmeans.predict(z)

    def normalized_sensors(self, df):
        """Return globally scaled or regime-normalized sensor z-scores aligned to df.index."""
        if not self.use_regimes:
            return pd.DataFrame(self.scaler.transform(df[self.sensors]), columns=self.sensors, index=df.index)
        regimes = self.regimes(df)
        norm = df[self.sensors].astype(float).copy()
        for r in range(self.n_regimes):
            mask = regimes == r
            if mask.any():
                mean, std = self.stats[r]
                norm.loc[mask] = (df.loc[mask, self.sensors] - mean) / std
        return norm

    # ---------------------------------------------------------------- transform any data
    def transform(self, df):
        df = df.sort_values(["unit", "cycle"])
        norm = self.normalized_sensors(df)
        parts = [df[["cycle"]] if self.use_regimes else df[["cycle"] + SETTINGS], norm]

        if self.use_rolling:
            # rolling features computed separately for each engine (never mixing engines)
            groups = norm.groupby(df["unit"])
            roll_mean = groups.rolling(ROLLING_WINDOW, min_periods=1).mean().reset_index(level=0, drop=True)
            roll_std = groups.rolling(ROLLING_WINDOW, min_periods=2).std().reset_index(level=0, drop=True).fillna(0)
            roll_mean.columns = [c + "_mean" for c in self.sensors]
            roll_std.columns = [c + "_std" for c in self.sensors]
            parts.extend([roll_mean.loc[df.index], roll_std.loc[df.index]])

        return pd.concat(parts, axis=1)
