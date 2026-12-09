"""Supplier disruption-risk model: probability that a supplier is disrupted next quarter.

Gradient-boosted trees (scikit-learn HistGradientBoosting) compared with a logistic regression
and with the rule buyers often use ("any Class I or II recall in the last year"). The model is
trained on quarters before the test year only, then re-scored each test quarter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES


@dataclass
class RiskModel:
    gbm: HistGradientBoostingClassifier
    logit: object

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.gbm.predict_proba(X[FEATURES])[:, 1]


def rule_score(X: pd.DataFrame) -> np.ndarray:
    return ((X["recalls_class1_4q"] + X["recalls_class2_4q"]) > 0).astype(float).to_numpy()


def fit_risk(train: pd.DataFrame, seed: int = 0) -> RiskModel:
    tr = train.dropna(subset=["target"])
    X, y = tr[FEATURES], tr["target"].astype(int)
    gbm = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=8,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
    gbm.fit(X, y)          # no class re-weighting: scores are used as probabilities in the scenarios
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)).fit(X, y)
    return RiskModel(gbm, logit)


def evaluate(model: RiskModel, test: pd.DataFrame) -> dict:
    te = test.dropna(subset=["target"])
    y = te["target"].astype(int).to_numpy()
    p_gbm = model.predict(te)
    p_log = model.logit.predict_proba(te[FEATURES])[:, 1]
    p_rule = rule_score(te)
    top = np.argsort(-p_gbm)[: max(1, int(0.1 * len(y)))]
    return {
        "n_test_rows": int(len(y)), "test_positive_rate": float(y.mean()),
        "gbm_roc_auc": float(roc_auc_score(y, p_gbm)), "gbm_pr_auc": float(average_precision_score(y, p_gbm)),
        "logistic_roc_auc": float(roc_auc_score(y, p_log)),
        "logistic_pr_auc": float(average_precision_score(y, p_log)),
        "rule_roc_auc": float(roc_auc_score(y, p_rule)), "rule_pr_auc": float(average_precision_score(y, p_rule)),
        "gbm_brier": float(brier_score_loss(y, p_gbm)),
        "constant_brier": float(brier_score_loss(y, np.full(len(y), y.mean()))),
        "mean_predicted": float(p_gbm.mean()),
        "top10pct_hit_rate": float(y[top].mean()),
    }
