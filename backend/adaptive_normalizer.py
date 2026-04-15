"""Adaptive per-feature normalizer: raw feature value → 0-100 score.

Each feature maintains a running mean (μ) and running standard deviation (σ).
On every incoming sample the system:

  1.  Computes the Normal-CDF score:
          score = Φ( (x − μ) / σ ) × 100           → value in [0, 100]
      where Φ is the standard normal CDF.
      50 means the feature is at its learned average for this user.
      90+ means the feature is unusually high; 10- means unusually low.

  2.  Updates the prior (μ, σ) with the new observation so the normalizer
      continuously adapts to the user's brain/voice/face activity over time.

Two update strategies
─────────────────────
  'ewma'   (default) – Exponentially Weighted Moving Average.
           Controls how fast old samples are forgotten via `alpha` (0–1).
           Smaller alpha = slower adaptation (more memory of the past).

  'window' – Simple sliding window of the last `window_size` samples.
           Exact mean/std over the window; more memory, larger buffer.

Initialisation from training data
───────────────────────────────────
Call `normalizer.initialize_from_data(X)` with a reference dataset to seed
the priors with population-level statistics, so the system starts
well-calibrated even on the first live sample.

You can also pass the scikit-learn scaler from an existing PCA bundle:
  `normalizer.initialize_from_scaler(scaler)` handles both StandardScaler
  and MinMaxScaler automatically.

Usage
─────
    norm = AdaptiveNormalizer(n_features=1401, alpha=0.05)
    norm.initialize_from_data(X_train)   # seed priors from training data

    # live loop
    for frame in live_stream:
        scores_0_100 = norm.transform(frame)   # updates priors automatically
        model_input  = norm.score_single(frame) # dry-run, no update

    norm.save('user_alice_normalizer.joblib')
    # later:
    norm2 = AdaptiveNormalizer.load('user_alice_normalizer.joblib')
"""
from __future__ import annotations

import math
import numpy as np
import joblib
from pathlib import Path
from typing import Literal

# Normal CDF using only stdlib math (scipy.stats.norm may be unavailable)
# Φ(x) = 0.5 * (1 + erf(x / sqrt(2)))
_SQRT2 = math.sqrt(2.0)
_norm_cdf = np.vectorize(lambda z: 0.5 * (1.0 + math.erf(float(z) / _SQRT2)))


class AdaptiveNormalizer:
    """Online, per-feature Normal-CDF normalizer.

    Parameters
    ----------
    n_features : int
        Number of features to normalise.
    mode : {'ewma', 'window'}
        Update algorithm.
    alpha : float
        EWMA decay rate in (0, 1).  Larger = faster adaptation.
        Ignored when mode='window'.
    window_size : int
        Number of recent samples to average over.
        Ignored when mode='ewma'.
    init_mean : float | array-like
        Starting prior mean.  Overridden by initialize_from_data / initialize_from_scaler.
    init_std : float | array-like
        Starting prior std.  A large value (e.g. 1.0) means a broad prior.
    min_std : float
        Floor on σ to avoid division by zero.
    """

    def __init__(
        self,
        n_features: int,
        mode: Literal['ewma', 'window'] = 'ewma',
        alpha: float = 0.05,
        window_size: int = 200,
        init_mean: float | np.ndarray = 0.0,
        init_std: float | np.ndarray = 1.0,
        min_std: float = 1e-6,
    ):
        self.n_features = n_features
        self.mode = mode
        self.alpha = alpha
        self.window_size = window_size
        self.min_std = min_std

        # Prior statistics
        self.mean: np.ndarray = np.broadcast_to(
            np.asarray(init_mean, dtype=np.float64), (n_features,)
        ).copy()
        self._var: np.ndarray = np.broadcast_to(
            np.asarray(init_std, dtype=np.float64) ** 2, (n_features,)
        ).copy()
        self.std: np.ndarray = np.sqrt(self._var)

        self.n_samples: int = 0

        # Sliding-window buffer (only used when mode='window')
        self._buffer: list[np.ndarray] = []

    # ------------------------------------------------------------------ #
    #  Core public API                                                     #
    # ------------------------------------------------------------------ #

    def transform(self, x: np.ndarray, update: bool = True) -> np.ndarray:
        """Convert raw features to 0–100 scores and (optionally) update priors.

        Parameters
        ----------
        x : array-like, shape (n_features,) or (n_samples, n_features)
        update : bool
            Whether to update the running statistics with the new sample(s).

        Returns
        -------
        scores : same shape as x, float64, values in [0, 100]
        """
        x = np.asarray(x, dtype=np.float64)
        single = x.ndim == 1
        if single:
            x = x[None, :]  # normalise to 2-D

        if x.shape[-1] != self.n_features:
            raise ValueError(
                f"AdaptiveNormalizer: expected {self.n_features} features, "
                f"got {x.shape[-1]}"
            )

        z = (x - self.mean) / np.maximum(self.std, self.min_std)
        scores = _norm_cdf(z) * 100.0

        if update:
            for sample in x:
                self._update_one(sample)

        return scores[0] if single else scores

    def score_single(self, x: np.ndarray) -> np.ndarray:
        """Transform without updating statistics (dry-run / inference-only)."""
        return self.transform(x, update=False)

    def update(self, x: np.ndarray) -> None:
        """Update running statistics without returning scores."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            self._update_one(x)
        else:
            for sample in x:
                self._update_one(sample)

    def reset(
        self,
        init_mean: float | np.ndarray = 0.0,
        init_std: float | np.ndarray = 1.0,
    ) -> None:
        """Reset statistics to broad priors (call when a new user session starts)."""
        self.mean = np.broadcast_to(
            np.asarray(init_mean, dtype=np.float64), (self.n_features,)
        ).copy()
        self._var = np.broadcast_to(
            np.asarray(init_std, dtype=np.float64) ** 2, (self.n_features,)
        ).copy()
        self.std = np.sqrt(self._var)
        self.n_samples = 0
        self._buffer = []

    # ------------------------------------------------------------------ #
    #  Seeding from training / scaler data                                #
    # ------------------------------------------------------------------ #

    def initialize_from_data(self, X: np.ndarray) -> None:
        """Seed priors from a reference dataset (e.g. training features).

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Population data used to compute initial mean and std.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != self.n_features:
            raise ValueError(
                f"initialize_from_data: expected {self.n_features} features, "
                f"got {X.shape[1]}"
            )
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self._var = np.maximum(std, self.min_std) ** 2
        self.std = np.sqrt(self._var)
        self.n_samples = len(X)

        # Populate window buffer with last window_size samples for window mode
        if self.mode == 'window':
            self._buffer = list(X[-self.window_size:])

    def initialize_from_scaler(self, scaler) -> None:
        """Seed priors from a fitted sklearn scaler (StandardScaler or MinMaxScaler).

        Reads `scaler.mean_` / `scaler.scale_`  (StandardScaler) or
        `scaler.data_min_` / `scaler.data_max_` (MinMaxScaler) to derive priors
        that match the distribution learned during training.
        """
        if hasattr(scaler, 'mean_') and hasattr(scaler, 'scale_'):
            # StandardScaler: mean_ is feature mean, scale_ is feature std
            init_mean = np.asarray(scaler.mean_, dtype=np.float64)
            init_std = np.asarray(scaler.scale_, dtype=np.float64)
        elif hasattr(scaler, 'data_min_') and hasattr(scaler, 'data_max_'):
            # MinMaxScaler: approximate mean as mid-point, std as range / 4
            data_min = np.asarray(scaler.data_min_, dtype=np.float64)
            data_max = np.asarray(scaler.data_max_, dtype=np.float64)
            init_mean = (data_min + data_max) / 2.0
            init_std = np.maximum((data_max - data_min) / 4.0, self.min_std)
        else:
            raise TypeError(
                "initialize_from_scaler only supports StandardScaler and MinMaxScaler"
            )

        if init_mean.shape[0] != self.n_features:
            raise ValueError(
                f"Scaler has {init_mean.shape[0]} features, "
                f"normalizer has {self.n_features}"
            )

        self.mean = init_mean
        self._var = np.maximum(init_std, self.min_std) ** 2
        self.std = np.sqrt(self._var)
        self.n_samples = 0

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #

    def save(self, path: str | Path) -> None:
        """Persist the normalizer (including learned priors) to disk."""
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> 'AdaptiveNormalizer':
        """Load a previously saved normalizer."""
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected AdaptiveNormalizer, got {type(obj)}")
        return obj

    # ------------------------------------------------------------------ #
    #  Diagnostics                                                         #
    # ------------------------------------------------------------------ #

    def get_stats(self) -> dict:
        """Return current prior statistics as a JSON-serialisable dict."""
        return {
            'n_samples': self.n_samples,
            'mode': self.mode,
            'alpha': self.alpha,
            'feature_mean_min': float(self.mean.min()),
            'feature_mean_max': float(self.mean.max()),
            'feature_std_min': float(self.std.min()),
            'feature_std_max': float(self.std.max()),
            'feature_mean': self.mean.tolist(),
            'feature_std': self.std.tolist(),
        }

    def __repr__(self) -> str:
        return (
            f"AdaptiveNormalizer(n_features={self.n_features}, mode={self.mode!r}, "
            f"alpha={self.alpha}, n_samples={self.n_samples})"
        )

    # ------------------------------------------------------------------ #
    #  Internal update helpers                                             #
    # ------------------------------------------------------------------ #

    def _update_one(self, x: np.ndarray) -> None:
        self.n_samples += 1
        if self.mode == 'ewma':
            self._ewma_update(x)
        else:
            self._window_update(x)

    def _ewma_update(self, x: np.ndarray) -> None:
        """Welford-style EWMA update for mean and variance.

        Uses the pre-update mean (delta_pre) and post-update mean (delta_post)
        to form an unbiased product that avoids the lag-1 correlation issue.
        """
        if self.n_samples == 1:
            # Anchor initial mean to the very first live sample
            self.mean = x.copy()
            return

        delta_pre = x - self.mean                                   # deviation before update
        self.mean = (1.0 - self.alpha) * self.mean + self.alpha * x # EWMA mean update
        delta_post = x - self.mean                                  # deviation after update

        # Variance update: product of pre/post deltas removes the bias
        self._var = (1.0 - self.alpha) * self._var + self.alpha * delta_pre * delta_post
        self._var = np.maximum(self._var, self.min_std ** 2)
        self.std = np.sqrt(self._var)

    def _window_update(self, x: np.ndarray) -> None:
        """Exact mean and std over a sliding window of size `window_size`."""
        self._buffer.append(x.copy())
        if len(self._buffer) > self.window_size:
            self._buffer.pop(0)
        arr = np.stack(self._buffer)             # (N, n_features)
        self.mean = arr.mean(axis=0)
        self.std = np.maximum(arr.std(axis=0, ddof=min(1, len(self._buffer) - 1)), self.min_std)
        self._var = self.std ** 2
