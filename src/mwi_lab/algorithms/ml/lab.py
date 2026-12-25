"""Phase 4 Machine Learning & Deep Learning Laboratory.

Enforces three strict modes:
1. Supervised Training (requires real features/signals + labels + group IDs)
2. Unsupervised Learning (K-Means, GMM, Isolation Forest)
3. Pretrained Model Inference

Never fakes training without supplied datasets; prevents data leakage via
group-based splitting (by phantom/subject/session) and fold-local scaling.
Optional PyTorch / XGBoost dependencies are checked cleanly via HAS_TORCH / HAS_XGBOOST.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from mwi_lab import HAS_TORCH, HAS_XGBOOST


@dataclass
class SupervisedEvalResult:
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: Optional[float]
    confusion_matrix: np.ndarray
    classification_report_text: str
    split_mode: str
    n_train: int
    n_test: int
    trained_model: Any
    scaler: StandardScaler


def run_supervised_classifier(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_type: Literal["svm", "random_forest", "xgboost"] = "svm",
    test_size: float = 0.25,
    seed: int = 42,
) -> SupervisedEvalResult:
    """Train and evaluate a classical classifier with strict group-based splitting & fold-local scaling."""
    X_2d = np.asarray(X, dtype=np.float64)
    if X_2d.ndim > 2:
        X_2d = X_2d.reshape(X_2d.shape[0], -1)
    y_arr = np.asarray(y)
    grp_arr = np.asarray(groups)
    if np.unique(grp_arr).size < 2:
        raise ValueError(
            "Group-based splitting requires at least 2 distinct subject/phantom/session groups to prevent leakage."
        )

    # Take the first random split whose two sides both hold every class; a model cannot learn or be
    # scored on a class it is not given.
    classes = np.unique(y_arr)
    splitter = GroupShuffleSplit(n_splits=50, test_size=test_size, random_state=seed)
    for train_idx, test_idx in splitter.split(X_2d, y_arr, grp_arr):
        if all(np.unique(y_arr[side]).size == classes.size for side in (train_idx, test_idx)):
            break
    else:
        raise ValueError(
            "No group split puts every class in both training and testing. Each class needs scans from at least 2 groups."
        )

    # Strict leakage prevention: fit scaler ONLY on training fold
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_2d[train_idx])
    X_test = scaler.transform(X_2d[test_idx])
    y_train, y_test = y_arr[train_idx], y_arr[test_idx]

    if model_type == "svm":
        clf: Any = SVC(kernel="rbf")
    elif model_type == "random_forest":
        clf = RandomForestClassifier(n_estimators=100, random_state=seed)
    elif model_type == "xgboost":
        if not HAS_XGBOOST:
            raise ImportError("Optional dependency 'xgboost' is not installed.")
        import xgboost as xgb
        clf = xgb.XGBClassifier(random_state=seed, eval_metric="logloss")
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    roc: Optional[float] = None
    if classes.size == 2:
        score = clf.decision_function(X_test) if hasattr(clf, "decision_function") else clf.predict_proba(X_test)[:, 1]
        roc = float(roc_auc_score(y_test, score))

    return SupervisedEvalResult(
        model_name=model_type,
        accuracy=float(accuracy_score(y_test, y_pred)),
        precision=float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        recall=float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        f1=float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        roc_auc=roc,
        confusion_matrix=confusion_matrix(y_test, y_pred),
        classification_report_text=classification_report(y_test, y_pred, zero_division=0),
        split_mode="GroupShuffleSplit (one split; use studies.cross_validate for a score with its uncertainty)",
        n_train=int(train_idx.size),
        n_test=int(test_idx.size),
        trained_model=clf,
        scaler=scaler,
    )


def run_unsupervised_learning(
    X: np.ndarray,
    method: Literal["kmeans", "gmm", "isolation_forest"] = "kmeans",
    n_clusters: int = 2,
    contamination: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Unsupervised clustering or anomaly detection without labels."""
    X_2d = np.asarray(X, dtype=np.float64)
    if X_2d.ndim > 2:
        X_2d = X_2d.reshape(X_2d.shape[0], -1)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_2d)

    if method == "kmeans":
        model = KMeans(n_clusters=n_clusters, n_init="auto", random_state=seed)
        labels = model.fit_predict(Xs)
        scores = model.transform(Xs).min(axis=1)
    elif method == "gmm":
        model = GaussianMixture(n_components=n_clusters, random_state=seed)
        labels = model.fit_predict(Xs)
        scores = -model.score_samples(Xs)
    elif method == "isolation_forest":
        model = IsolationForest(contamination=contamination, random_state=seed)
        labels = model.fit_predict(Xs)  # -1 = anomaly, +1 = normal
        scores = -model.score_samples(Xs)
    else:
        raise ValueError(f"Unknown unsupervised method: {method}")

    return {"method": method, "labels": labels, "scores": scores, "model": model, "scaler": scaler}


# ---- Optional PyTorch Deep Learning Architectures (#10, #11, #30, #31, #32, #33, #38) ----

def require_torch() -> Any:
    if not HAS_TORCH:
        raise ImportError(
            "PyTorch ('torch') is not installed. Install optional extra `pip install .[dl]` or use Colab_Engine_Bridge.ipynb."
        )
    import torch
    return torch


def build_ann_direct_inversion(input_dim: int, output_dim: int) -> Any:
    """Algorithm #10: Fully-Connected ANN for global inverse scattering."""
    torch = require_torch()
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(input_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, output_dim),
    )


def build_cnn_classifier(in_channels: int, num_classes: int, spatial_1d: bool = False) -> Any:
    """Algorithm #30: 1D or 2D CNN classifier."""
    torch = require_torch()
    import torch.nn as nn
    if spatial_1d:
        return nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Linear(16 * 8, num_classes),
        )
    return nn.Sequential(
        nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(16 * 16, num_classes),
    )


def build_lstm_classifier(input_size: int, hidden_size: int, num_classes: int) -> Any:
    """Algorithm #31: LSTM sequence classifier."""
    torch = require_torch()
    import torch.nn as nn

    class LSTMNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, num_classes)

        def forward(self, x: Any) -> Any:
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    return LSTMNet()


def select_diffusion_candidate_by_forward_model(
    candidates: np.ndarray,
    measured_F: np.ndarray,
    forward_fn: Any,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Algorithm #32 Physics-Based Selection step: pick argmin_i ||F_meas - A(chi^(i))||^2."""
    residuals = []
    for cand in candidates:
        F_sim = forward_fn(cand)
        residuals.append(float(np.sum(np.abs(measured_F - F_sim) ** 2)))
    res_arr = np.asarray(residuals, dtype=np.float64)
    best_i = int(np.argmin(res_arr))
    return best_i, candidates[best_i], res_arr
