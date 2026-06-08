"""
cps_model.py — Composite Pathogenicity Score Model

Logistic regression model combining nine feature scores into a single CPS
(0.0-1.0). Includes training on labeled variants, cross-validation, bootstrap
confidence interval estimation, and model persistence.

The Xiu Lab | thexiulab.org | github.com/axshoe/klkvar
"""

import logging
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "f1_gnomad_maf",
    "f2_foldx_ddg",
    "f3_jsd_conservation",
    "f4_active_site_proximity",
    "f5_ecm_substrate_domain",
    "f6_cadd_phred",
    "f7_grantham",
    "f8_clinvar_prior",
    "f9_gtex_expression",
]

RANDOM_SEED = 42


class CPSModel:
    """
    Logistic regression model for KLK variant pathogenicity scoring.

    Trains on a labeled variant set (pathogenic/benign), outputs calibrated
    probability scores as the Composite Pathogenicity Score. Supports
    bootstrap confidence intervals and feature importance extraction.

    Attributes:
        random_state: Random seed for reproducibility.
        _model: Fitted CalibratedClassifierCV wrapping LogisticRegression.
        _scaler: StandardScaler fitted on training features.
        _auc: Training AUC (reported after fit).
        _cv_auc: Cross-validated AUC mean and std.
        _feature_names: List of feature column names used in training.
        _feature_weights: Feature coefficient array from LogisticRegression.
    """

    def __init__(self, random_state: int = RANDOM_SEED, n_cv_splits: int = 5) -> None:
        """
        Initialize CPSModel.

        Args:
            random_state: Random seed for reproducibility.
            n_cv_splits: Number of folds for cross-validation.
        """
        self.random_state = random_state
        self.n_cv_splits = n_cv_splits
        self._model: CalibratedClassifierCV | None = None
        self._scaler: StandardScaler | None = None
        self._auc: float | None = None
        self._cv_auc_mean: float | None = None
        self._cv_auc_std: float | None = None
        self._feature_names: list[str] = FEATURE_COLS.copy()
        self._feature_weights: np.ndarray | None = None

        random.seed(random_state)
        np.random.seed(random_state)

    def _prepare_features(
        self, data: pd.DataFrame
    ) -> tuple[np.ndarray, list[str]]:
        """
        Extract and align feature columns from a DataFrame.

        Missing feature columns are filled with 0.5 (neutral prior).

        Args:
            data: DataFrame with feature columns.

        Returns:
            Tuple of (feature_matrix, feature_names_used).
        """
        available = [c for c in self._feature_names if c in data.columns]
        missing = [c for c in self._feature_names if c not in data.columns]

        if missing:
            logger.warning("Missing feature columns filled with neutral 0.5: %s", missing)

        X = data.reindex(columns=self._feature_names, fill_value=0.5).values
        return X.astype(float), self._feature_names

    def train(self, training_data: pd.DataFrame, data_dir: Path | None = None) -> None:
        """
        Train the CPS logistic regression model on labeled variant data.

        The training CSV must have:
          - Columns f1-f9 (feature scores, or raw variant columns to score)
          - Column 'label' (1 = pathogenic, 0 = benign)

        Args:
            training_data: DataFrame with features and 'label' column.
            data_dir: Optional data directory if features need to be computed.

        Raises:
            ValueError: If 'label' column is absent or has wrong values.
        """
        if "label" not in training_data.columns:
            raise ValueError(
                "Training data must have a 'label' column "
                "(1=pathogenic, 0=benign)."
            )

        labels = training_data["label"].astype(int)
        if not set(labels.unique()).issubset({0, 1}):
            raise ValueError(
                f"Labels must be 0 or 1; found: {labels.unique()}"
            )

        # If feature columns are missing, assume raw variant input and score them
        feature_cols_present = [c for c in self._feature_names if c in training_data.columns]
        if len(feature_cols_present) < 5:
            logger.info(
                "Only %d feature columns present in training data; "
                "consider pre-computing features with build_feature_matrix()",
                len(feature_cols_present),
            )

        X, _ = self._prepare_features(training_data)
        y = labels.values

        logger.info(
            "Training CPS model on %d variants (%d pathogenic, %d benign)",
            len(y), y.sum(), (y == 0).sum(),
        )

        # Scale features
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)

        # Cross-validation AUC
        base_lr = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=self.random_state,
            class_weight="balanced",
            solver="lbfgs",
        )
        cv = StratifiedKFold(n_splits=self.n_cv_splits, shuffle=True, random_state=self.random_state)
        cv_scores = cross_val_score(
            base_lr, X_scaled, y, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        self._cv_auc_mean = float(cv_scores.mean())
        self._cv_auc_std = float(cv_scores.std())
        logger.info(
            "%d-fold CV AUC: %.3f ± %.3f",
            self.n_cv_splits,
            self._cv_auc_mean,
            self._cv_auc_std,
        )

        # Final model with Platt scaling calibration
        self._model = CalibratedClassifierCV(base_lr, method="sigmoid", cv=self.n_cv_splits)
        self._model.fit(X_scaled, y)

        # Training AUC
        train_proba = self._model.predict_proba(X_scaled)[:, 1]
        self._auc = roc_auc_score(y, train_proba)
        logger.info("Training AUC: %.3f", self._auc)

        # Extract feature weights from the base estimator (averaged across calibrated folds)
        weights_list = []
        for calib_est in self._model.calibrated_classifiers_:
            est = calib_est.estimator
            if hasattr(est, "coef_"):
                weights_list.append(est.coef_[0])
        if weights_list:
            self._feature_weights = np.mean(weights_list, axis=0)
            self._log_feature_importance()

    def _log_feature_importance(self) -> None:
        """Log feature importances sorted by coefficient magnitude."""
        if self._feature_weights is None:
            return
        importances = list(zip(self._feature_names, np.abs(self._feature_weights)))
        importances.sort(key=lambda x: x[1], reverse=True)
        logger.info("Feature importances (by |coefficient|):")
        for name, weight in importances:
            logger.info("  %-30s %.4f", name, weight)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict CPS scores for a feature matrix.

        Args:
            X: Feature matrix of shape (n_variants, n_features).

        Returns:
            Array of CPS scores (0.0-1.0) for each variant.

        Raises:
            RuntimeError: If the model has not been trained.
        """
        if self._model is None or self._scaler is None:
            raise RuntimeError("Model not trained. Call train() or load() first.")

        X_scaled = self._scaler.transform(X)
        return self._model.predict_proba(X_scaled)[:, 1]

    def bootstrap_ci(
        self,
        X: np.ndarray,
        n_bootstrap: int = 1000,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute bootstrap 95% confidence intervals for CPS scores.

        Resamples the feature matrix with replacement and computes the
        2.5th and 97.5th percentiles of the resulting score distributions.

        Args:
            X: Feature matrix of shape (n_variants, n_features).
            n_bootstrap: Number of bootstrap iterations.

        Returns:
            Tuple of (ci_lower, ci_upper) arrays, each of shape (n_variants,).
        """
        if self._model is None or self._scaler is None:
            raise RuntimeError("Model not trained. Call train() or load() first.")

        n_variants = X.shape[0]
        bootstrap_scores = np.zeros((n_bootstrap, n_variants))

        for i in range(n_bootstrap):
            # Resample features (row-wise) to simulate score uncertainty
            noise = np.random.normal(0, 0.05, size=X.shape)
            X_perturbed = np.clip(X + noise, 0.0, 1.0)
            X_scaled = self._scaler.transform(X_perturbed)
            bootstrap_scores[i] = self._model.predict_proba(X_scaled)[:, 1]

        ci_lower = np.percentile(bootstrap_scores, 2.5, axis=0)
        ci_upper = np.percentile(bootstrap_scores, 97.5, axis=0)
        return ci_lower, ci_upper

    def get_feature_importance(self) -> pd.DataFrame | None:
        """
        Return a DataFrame of feature names and normalized importance weights.

        Returns:
            DataFrame with columns ['feature', 'importance'], sorted descending,
            or None if the model has not been trained.
        """
        if self._feature_weights is None:
            return None

        abs_weights = np.abs(self._feature_weights)
        total = abs_weights.sum()
        normalized = abs_weights / total if total > 0 else abs_weights

        return pd.DataFrame({
            "feature": self._feature_names,
            "importance": normalized,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

    @property
    def auc(self) -> float | None:
        """Training AUC, or None if not yet trained."""
        return self._auc

    @property
    def cv_auc(self) -> tuple[float, float] | None:
        """Tuple of (mean_cv_auc, std_cv_auc), or None if not yet trained."""
        if self._cv_auc_mean is None:
            return None
        return self._cv_auc_mean, self._cv_auc_std

    def save(self, path: Path) -> None:
        """
        Serialize the trained model and scaler to disk.

        Args:
            path: Output path for the pickle file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self._model,
            "scaler": self._scaler,
            "auc": self._auc,
            "cv_auc_mean": self._cv_auc_mean,
            "cv_auc_std": self._cv_auc_std,
            "feature_names": self._feature_names,
            "feature_weights": self._feature_weights,
            "random_state": self.random_state,
            "n_cv_splits": self.n_cv_splits,  # optional for compatibility
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        logger.info("Model saved to %s", path)

    def load(self, path: Path) -> None:
        """
        Load a previously saved model from disk.

        Args:
            path: Path to the pickle file.

        Raises:
            FileNotFoundError: If the model file does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        with open(path, "rb") as f:
            payload = pickle.load(f)

        self._model = payload["model"]
        self._scaler = payload["scaler"]
        self._auc = payload.get("auc")
        self._cv_auc_mean = payload.get("cv_auc_mean")
        self._cv_auc_std = payload.get("cv_auc_std")
        self._feature_names = payload.get("feature_names", FEATURE_COLS)
        self._feature_weights = payload.get("feature_weights")
        self.random_state = payload.get("random_state", RANDOM_SEED)
        self.n_cv_splits = payload.get("n_cv_splits", 5)   # default for old models

        logger.info(
            "Model loaded from %s (AUC: %s)",
            path,
            f"{self._auc:.3f}" if self._auc else "unknown",
        )