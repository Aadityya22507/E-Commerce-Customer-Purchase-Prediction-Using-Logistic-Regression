"""Reusable preprocessing transformer for the ShopSmart project."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class IQRClipper(BaseEstimator, TransformerMixin):
    """Cap numerical values using IQR limits learned from training rows only."""
    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(
            getattr(X, "columns", [f"x{i}" for i in range(np.asarray(X).shape[1])]),
            dtype=object,
        )
        values = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(values, 25, axis=0)
        q3 = np.nanpercentile(values, 75, axis=0)
        spread = q3 - q1
        self.lower_bounds_ = q1 - self.factor * spread
        self.upper_bounds_ = q3 + self.factor * spread
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        return np.clip(values, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.feature_names_in_, dtype=object)
