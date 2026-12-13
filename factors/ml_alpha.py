"""LightGBM cross-sectional model with purged, date-based train/validation/test splits."""
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from factors.library import MultiFactorEngine

try:
    import lightgbm as lgb
    HAS_LGBM = True
except (ImportError, OSError):  # OSError: the OpenMP runtime is missing
    HAS_LGBM = False


class MLAlphaModel:
    """Predicts each asset's forward return relative to the universe average."""

    def __init__(self, n_estimators: int = 200, max_depth: int = 4, learning_rate: float = 0.05,
                 num_leaves: int = 15, horizon: int = 21):
        self.horizon = horizon
        self.params = {
            "objective": "regression", "n_estimators": n_estimators, "max_depth": max_depth,
            "learning_rate": learning_rate, "num_leaves": num_leaves, "min_child_samples": 50,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
            "random_state": 42, "verbose": -1,
        }
        self.model = None
        self.feature_names = None
        self.train_end = None

    @staticmethod
    def build_features(prices: pd.DataFrame, volume: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
        engine = MultiFactorEngine
        features = {
            "momentum_126d": engine.momentum(prices, lookback=126, skip=21),
            "momentum_63d": engine.momentum(prices, lookback=63, skip=5),
            "reversal_5d": engine.short_term_reversal(prices, lookback=5),
            "low_vol_63d": engine.low_volatility(prices, lookback=63),
            "trend_50_200": engine.trend_following(prices, fast=50, slow=200),
            "ma_ratio_20d": prices / prices.rolling(20).mean() - 1.0,
            "dist_from_high_252d": prices / prices.rolling(252).max() - 1.0,
        }
        if volume is not None and not volume.empty:
            average = volume.rolling(20).mean()
            features["volume_surprise"] = (volume - average) / (average + 1e-8)
        return features

    @staticmethod
    def stack_features(features: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        X = pd.concat({name: df.stack() for name, df in features.items()}, axis=1)
        X.index.names = ["date", "ticker"]
        return X.sort_index()

    @staticmethod
    def build_dataset(prices: pd.DataFrame, forward_horizon: int = 21,
                      volume: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.Series]:
        X = MLAlphaModel.stack_features(MLAlphaModel.build_features(prices, volume))
        forward = prices.shift(-forward_horizon) / prices - 1.0
        y = forward.sub(forward.mean(axis=1), axis=0).stack()
        y.index.names = ["date", "ticker"]
        data = X.join(y.rename("target")).dropna()
        return data.drop(columns="target"), data["target"]

    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """60/20/20 split by date, dropping `horizon` dates before each boundary.

        Validation is used for early stopping only; reported metrics come from the
        untouched test block.
        """
        if not HAS_LGBM:
            raise ImportError("LightGBM is unavailable. Run: pip install lightgbm")
        dates = X.index.get_level_values("date")
        unique = dates.unique().sort_values()
        first_val, first_test = int(len(unique) * 0.6), int(len(unique) * 0.8)
        if first_val <= self.horizon or first_test - first_val <= self.horizon:
            raise ValueError("Not enough history to train: choose an earlier start date.")

        train = dates < unique[first_val - self.horizon]
        val = (dates >= unique[first_val]) & (dates < unique[first_test - self.horizon])
        test = dates >= unique[first_test]

        self.feature_names = list(X.columns)
        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(X[train], y[train], eval_X=X[val], eval_y=y[val],
                       callbacks=[lgb.early_stopping(50, verbose=False)])
        self.train_end = unique[first_test - 1]

        scored = pd.DataFrame({"pred": self.model.predict(X[test]), "y": y[test]}, index=X[test].index)
        daily = pd.Series({
            date: day["pred"].rank().corr(day["y"].rank())
            for date, day in scored.groupby(level="date")
            if day["pred"].nunique() > 1 and day["y"].nunique() > 1
        }, dtype=float)
        mean = daily.mean() if len(daily) else 0.0
        std = daily.std() if len(daily) > 1 else 0.0
        self.validation_metrics = {
            "Test Rank IC": float(mean),
            "Test IC t-stat": float(mean / std * np.sqrt(len(daily) / self.horizon)) if std > 0 else 0.0,
            "Train Samples": int(train.sum()),
            "Val Samples": int(val.sum()),
            "Test Samples": int(test.sum()),
            "Best Iteration": int(self.model.best_iteration_ or self.params["n_estimators"]),
        }
        return self.validation_metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained yet. Call train() first.")
        return self.model.predict(X[self.feature_names])

    def feature_importance(self) -> pd.Series:
        if self.model is None:
            return pd.Series(dtype=float)
        return pd.Series(self.model.feature_importances_, index=self.feature_names).sort_values(ascending=False)


class PurgedTimeSeriesCV:
    """Expanding-window folds over unique dates with a purge gap before each test block."""

    def __init__(self, n_splits: int = 5, purge_days: int = 21):
        self.n_splits = n_splits
        self.purge_days = purge_days

    def split(self, X: pd.DataFrame):
        dates = X.index.get_level_values(0)
        unique = dates.unique().sort_values()
        fold = len(unique) // (self.n_splits + 1)
        for i in range(1, self.n_splits + 1):
            train_stop = i * fold - self.purge_days
            if train_stop <= 0:
                continue
            train = np.flatnonzero(dates < unique[train_stop])
            test_dates = unique[i * fold:(i + 1) * fold]
            yield train, np.flatnonzero(dates.isin(test_dates))


class AlphaEnsemble:
    """Blend ML predictions with the rule-based composite.

    ML scores are used only after the data the model was fitted on; earlier dates
    fall back to the composite, so a backtest never sees in-sample predictions.
    """

    def __init__(self, ml_weight: float = 0.5):
        self.ml_weight = ml_weight
        self.ml_model = MLAlphaModel()

    def fit(self, prices: pd.DataFrame, volume: Optional[pd.DataFrame] = None):
        X, y = MLAlphaModel.build_dataset(prices, self.ml_model.horizon, volume)
        self.ml_model.train(X, y)
        return self

    def get_signal(self, prices: pd.DataFrame, composite_z: pd.DataFrame,
                   volume: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        X = MLAlphaModel.stack_features(MLAlphaModel.build_features(prices, volume))
        X = X[X.index.get_level_values("date") > self.ml_model.train_end].dropna()
        signal = composite_z.copy()
        if X.empty:
            return signal
        predictions = pd.Series(self.ml_model.predict(X), index=X.index).unstack()
        ml_z = MultiFactorEngine.winsorize_zscore(predictions.reindex(columns=prices.columns))
        blended = self.ml_weight * ml_z + (1 - self.ml_weight) * composite_z.loc[ml_z.index]
        signal.loc[ml_z.index] = MultiFactorEngine.winsorize_zscore(blended)
        return signal
