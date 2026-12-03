"""Machine-learning models (linear, regularized, tree ensembles, and neural network)
plus a small wrapper that keeps features + model together.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor

from .preprocessing import FeatureBuilder

RUL_CAP = 125   # piecewise-linear target: an engine counts as "healthy" until its RUL drops below 125


def make_model(name):
    if name == "Linear Regression":
        return LinearRegression()
    if name == "Ridge Regression":
        return Ridge(alpha=10.0)
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.5,
                                     n_jobs=-1, random_state=42)
    if name == "Gradient Boosting":
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                             random_state=42)
    if name == "Neural Network (MLP)":
        return MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=150, batch_size=256,
                            early_stopping=True, validation_fraction=0.1,
                            n_iter_no_change=10, random_state=42)
    raise ValueError(name)


MODEL_NAMES = [
    "Linear Regression",
    "Ridge Regression",
    "Random Forest",
    "Gradient Boosting",
    "Neural Network (MLP)",
]


class RULPredictor:
    """Feature builder + regression model."""

    def __init__(self, model_name, mode):
        self.model_name = model_name
        self.mode = mode
        self.features = FeatureBuilder(mode)
        self.model = make_model(model_name)

    def fit(self, train):
        self.features.fit(train)                              # fitted on training data only
        X = self.features.transform(train)
        y = np.minimum(train.loc[X.index, "RUL"], RUL_CAP)    # clipped target
        self.model.fit(X, y)
        self.feature_names = list(X.columns)
        return self

    def predict(self, df):
        X = self.features.transform(df)
        pred = np.clip(self.model.predict(X), 0, RUL_CAP)
        return pd.Series(pred, index=X.index).reindex(df.index)

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        return joblib.load(path)
