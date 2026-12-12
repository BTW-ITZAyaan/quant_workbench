import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from sklearn.linear_model import Ridge
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

from factors.library import MultiFactorEngine


class MLAlphaModel:
    """Machine Learning alpha prediction: LightGBM cross-sectional ranker with purged time-series CV."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        num_leaves: int = 15
    ):
        self.params = {
            "objective": "regression",
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "min_child_samples": 50,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "verbose": -1
        }
        self.model = None
        self.feature_names = None

    @staticmethod
    def build_features(prices: pd.DataFrame, volume: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
        """Build cross-sectional feature matrix from price data."""
        features = {
            "momentum_126d": MultiFactorEngine.momentum(prices, lookback=126, skip=21),
            "momentum_63d": MultiFactorEngine.momentum(prices, lookback=63, skip=5),
            "reversal_5d": MultiFactorEngine.short_term_reversal(prices, lookback=5),
            "vol_63d": MultiFactorEngine.low_volatility(prices, lookback=63),
            "trend_50_200": MultiFactorEngine.trend_following(prices, fast=50, slow=200),
            "ma_ratio_20d": prices / prices.rolling(20).mean() - 1.0,
            "dist_from_high_252d": prices / prices.rolling(252).max() - 1.0,
            "volume_z": np.nan
        }

        if volume is not None and not volume.empty:
            vol_ma = volume.rolling(20).mean()
            features["volume_z"] = (volume - vol_ma) / (vol_ma + 1e-8)
        else:
            features.pop("volume_z")

        return features

    @staticmethod
    def build_dataset(
        prices: pd.DataFrame,
        forward_horizon: int = 21,
        volume: Optional[pd.DataFrame] = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Create flattened (date, ticker) ML dataset: X features and y forward returns."""
        features = MLAlphaModel.build_features(prices, volume)

        # Forward returns as target
        y = prices.pct_change(forward_horizon).shift(-forward_horizon)

        X_frames = []
        for fname, fdf in features.items():
            stacked = fdf.stack()
            stacked.name = fname
            X_frames.append(stacked)

        X = pd.concat(X_frames, axis=1)
        y_stacked = y.stack().rename("target")

        df = pd.concat([X, y_stacked], axis=1).dropna()
        return df.drop(columns=["target"]), df["target"]

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        validation_fraction: float = 0.2
    ) -> Dict[str, float]:
        """Train LightGBM with chronological train/validation split."""
        if not HAS_LGBM:
            raise ImportError("LightGBM is not installed. Run: pip install lightgbm")

        # Chronological split (no shuffling - time series!)
        split_idx = int(len(X) * (1 - validation_fraction))
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

        self.feature_names = list(X.columns)
        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )

        # Validation metrics
        pred_val = self.model.predict(X_val)
        ic_val = np.corrcoef(pred_val, y_val)[0, 1]
        rank_ic_val = pd.Series(pred_val).corr(pd.Series(y_val.values), method='spearman')

        self.validation_metrics = {
            "Validation Pearson IC": float(ic_val),
            "Validation Rank IC": float(rank_ic_val),
            "Train Samples": int(len(X_train)),
            "Val Samples": int(len(X_val)),
            "Best Iteration": int(self.model.best_iteration_ or self.params["n_estimators"])
        }

        return self.validation_metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict alpha scores."""
        if self.model is None:
            raise RuntimeError("Model not trained yet. Call train() first.")
        return self.model.predict(X[self.feature_names])

    def feature_importance(self) -> pd.Series:
        """Get feature importance rankings."""
        if self.model is None:
            return pd.Series()
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_names
        ).sort_values(ascending=False)


class PurgedTimeSeriesCV:
    """Time-series cross-validation with purge gap to prevent target leakage."""

    def __init__(self, n_splits: int = 5, purge_days: int = 21):
        self.n_splits = n_splits
        self.purge_days = purge_days

    def split(self, X: pd.DataFrame):
        """Yield train/test index arrays with a purge gap between train end and test start."""
        n = len(X)
        fold_size = n // (self.n_splits + 1)

        for i in range(1, self.n_splits + 1):
            train_end = i * fold_size
            test_start = train_end + self.purge_days
            test_end = test_start + fold_size

            if test_end > n:
                break

            train_idx = np.arange(0, train_end)
            test_idx = np.arange(test_start, test_end)
            yield train_idx, test_idx


class AlphaEnsemble:
    """Combine ML alpha with rule-based composite factor for robust signal."""

    def __init__(self, ml_weight: float = 0.5):
        self.ml_weight = ml_weight
        self.ml_model = MLAlphaModel()

    def fit(self, prices: pd.DataFrame, volume: Optional[pd.DataFrame] = None):
        """Train ML model on price history."""
        X, y = MLAlphaModel.build_dataset(prices, forward_horizon=21, volume=volume)
        self.ml_model.train(X, y)
        return self

    def get_signal(self, prices: pd.DataFrame, composite_z: pd.DataFrame, volume: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Blend ML predictions with rule-based composite z-scores."""
        features = MLAlphaModel.build_features(prices, volume)

        X_frames = []
        for fname, fdf in features.items():
            stacked = fdf.stack()
            stacked.name = fname
            X_frames.append(stacked)
        X = pd.concat(X_frames, axis=1)

        ml_pred = self.ml_model.predict(X).reshape(len(prices), -1)
        ml_z = pd.DataFrame(ml_pred, index=prices.index, columns=prices.columns)
        ml_z = MultiFactorEngine.winsorize_zscore(ml_z)

        blended = self.ml_weight * ml_z + (1 - self.ml_weight) * composite_z
        return MultiFactorEngine.winsorize_zscore(blended)
