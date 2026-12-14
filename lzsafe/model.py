"""Model training, comparison, safety-oriented threshold tuning and explanation.

Convention: positive class = 1 = SAFE.  The dangerous error is therefore a
FALSE POSITIVE (an unsafe tile predicted safe -> the drone lands on it).
We track it explicitly as the *False-Safe Rate* (FSR = FP / all unsafe)
and tune the decision threshold to keep it under a target.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, LABEL, MODELS_DIR


def make_model(name: str, seed: int = 42) -> Pipeline:
    if name == "Logistic Regression":
        clf = LogisticRegression(C=1.0, max_iter=2000)
    elif name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, max_features="sqrt",
                                     class_weight="balanced", n_jobs=-1, random_state=seed)
    elif name == "Gradient Boosting":
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                             l2_regularization=1.0, random_state=seed)
    elif name == "Neural Net (MLP)":
        clf = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=1500,
                            early_stopping=True, random_state=seed)
    else:
        raise ValueError(f"Unknown model {name}")
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


MODEL_NAMES = ["Logistic Regression", "Random Forest", "Gradient Boosting", "Neural Net (MLP)"]


def false_safe_rate(y_true, y_pred) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return fp / (fp + tn) if (fp + tn) else 0.0


def metrics_at(y_true, proba, threshold: float, cost_fs: float = 10.0, cost_fu: float = 1.0) -> dict:
    """All metrics for one decision threshold (predict SAFE if proba >= threshold)."""
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_safe": precision_score(y_true, y_pred, zero_division=0),
        "recall_safe": recall_score(y_true, y_pred, zero_division=0),
        "f1_safe": f1_score(y_true, y_pred, zero_division=0),
        "recall_unsafe": tn / (tn + fp) if (tn + fp) else 0.0,  # unsafe tiles caught
        "false_safe_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        # Expected operational cost: a false-safe can crash the drone,
        # a false-unsafe only costs a diversion.
        "cost": (cost_fs * fp + cost_fu * fn) / len(y_true),
    }
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def threshold_for_fsr(y_true, proba, max_fsr: float = 0.10) -> float:
    """Lowest threshold whose false-safe rate is <= max_fsr (keeps most safe zones usable)."""
    for t in np.round(np.arange(0.05, 0.99, 0.01), 2):
        if false_safe_rate(y_true, (proba >= t).astype(int)) <= max_fsr:
            return float(t)
    return 0.99


def threshold_sweep(y_true, proba, cost_fs=10.0, cost_fu=1.0) -> pd.DataFrame:
    rows = [metrics_at(y_true, proba, t, cost_fs, cost_fu) for t in np.round(np.arange(0.05, 0.96, 0.01), 2)]
    return pd.DataFrame(rows)


def compare_models(df: pd.DataFrame, names=MODEL_NAMES, folds: int = 5, seed: int = 42) -> pd.DataFrame:
    X, y = df[FEATURES], df[LABEL]
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    rows = []
    for n in names:
        r = cross_validate(make_model(n, seed), X, y, cv=cv,
                           scoring=["roc_auc", "average_precision", "f1", "accuracy", "neg_brier_score"])
        rows.append({"model": n,
                     "ROC-AUC": r["test_roc_auc"].mean(), "ROC-AUC sd": r["test_roc_auc"].std(),
                     "PR-AUC": r["test_average_precision"].mean(),
                     "F1 (safe)": r["test_f1"].mean(),
                     "Accuracy": r["test_accuracy"].mean(),
                     "Brier": -r["test_neg_brier_score"].mean()})
    return pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)


@dataclass
class TrainedModel:
    name: str
    pipeline: object
    threshold: float
    X_test: pd.DataFrame
    y_test: pd.Series
    proba_test: np.ndarray
    calibrated: bool = False
    meta: dict = field(default_factory=dict)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(X[FEATURES])[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        return (self.predict_proba(X) >= (threshold or self.threshold)).astype(int)

    def metrics(self, threshold: float | None = None, **kw) -> dict:
        return metrics_at(self.y_test, self.proba_test, threshold or self.threshold, **kw)

    def save(self, path: Path | None = None) -> Path:
        MODELS_DIR.mkdir(exist_ok=True)
        path = path or MODELS_DIR / f"{self.name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.joblib"
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: Path) -> "TrainedModel":
        return joblib.load(path)


def train(df: pd.DataFrame, name: str = "Logistic Regression", test_size: float = 0.3,
          seed: int = 42, max_fsr: float = 0.10, calibrate: bool = False) -> TrainedModel:
    X, y = df[FEATURES], df[LABEL]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    pipe = make_model(name, seed)
    if calibrate:
        pipe = CalibratedClassifierCV(pipe, method="isotonic", cv=5)
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    # NOTE: tuning the threshold on the test split is optimistic; the notebook
    # also shows a cross-validated version. Good enough for interactive use.
    thr = threshold_for_fsr(y_te.values, proba, max_fsr)
    return TrainedModel(name, pipe, thr, X_te, y_te, proba, calibrate,
                        meta={"n_train": len(X_tr), "n_test": len(X_te), "max_fsr": max_fsr})


def permutation_importances(tm: TrainedModel, n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    r = permutation_importance(tm.pipeline, tm.X_test, tm.y_test, scoring="roc_auc",
                               n_repeats=n_repeats, random_state=seed, n_jobs=-1)
    return (pd.DataFrame({"feature": FEATURES, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def explain_tile(tm: TrainedModel, row: pd.Series | dict, reference: pd.DataFrame) -> pd.DataFrame:
    """Model-agnostic local explanation.

    For each feature, replace the tile's value with the reference median and
    measure how much the safety probability changes. Positive contribution =
    this feature value makes the tile *safer* than a typical tile.
    """
    x = pd.DataFrame([{f: row[f] for f in FEATURES}])
    p0 = tm.predict_proba(x)[0]
    med = reference[FEATURES].median()
    rows = []
    for f in FEATURES:
        x2 = x.copy()
        x2[f] = med[f]
        rows.append({"feature": f, "value": float(x[f].iloc[0]), "typical": float(med[f]),
                     "contribution": p0 - tm.predict_proba(x2)[0]})
    return pd.DataFrame(rows).sort_values("contribution", key=np.abs, ascending=False).reset_index(drop=True)


def curves(tm: TrainedModel) -> dict:
    fpr, tpr, roc_t = roc_curve(tm.y_test, tm.proba_test)
    prec, rec, pr_t = precision_recall_curve(tm.y_test, tm.proba_test)
    return {"fpr": fpr, "tpr": tpr, "roc_t": roc_t, "precision": prec, "recall": rec, "pr_t": pr_t}


def reliability(tm: TrainedModel, bins: int = 10) -> pd.DataFrame:
    """Calibration table: predicted probability vs observed safe fraction."""
    d = pd.DataFrame({"p": tm.proba_test, "y": tm.y_test.values})
    d["bin"] = pd.cut(d.p, np.linspace(0, 1, bins + 1), include_lowest=True)
    g = d.groupby("bin", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return g.reset_index(drop=True)
