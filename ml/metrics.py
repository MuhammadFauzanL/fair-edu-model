"""Modul perhitungan metrik performa, keadilan kelompok, dan Bootstrap 95% CI."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    count,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_positive_rate,
    false_positive_rate_difference,
    selection_rate,
    true_positive_rate,
    true_positive_rate_difference,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.config import BOOTSTRAP_N_RESAMPLES, GENDER_LABELS, RANDOM_SEED


def compute_point_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_prob: pd.Series | np.ndarray,
    sensitive_features: pd.Series | np.ndarray,
    baseline_tpr_by_group: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Menghitung metrik utilitas, efisiensi caseload, keadilan Fairlearn, dan subkelompok."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    y_pr = np.asarray(y_prob, dtype=float)
    a_arr = np.asarray(sensitive_features, dtype=int)

    acc = float(accuracy_score(y_t, y_p))
    prec = float(precision_score(y_t, y_p, zero_division=0))
    rec = float(recall_score(y_t, y_p, zero_division=0))
    f1 = float(f1_score(y_t, y_p, zero_division=0))
    auc = float(roc_auc_score(y_t, y_pr))

    caseload_flagged = int(np.sum(y_p == 1))
    caseload_pct = float(caseload_flagged / len(y_p))

    mf = MetricFrame(
        metrics={
            "count": count,
            "selection_rate": selection_rate,
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
        },
        y_true=y_t,
        y_pred=y_p,
        sensitive_features=a_arr,
    )

    dp_diff = float(demographic_parity_difference(y_t, y_p, sensitive_features=a_arr))
    if np.sum(y_p == 1) == 0:
        disparate_impact = 0.0
    else:
        disparate_impact = float(demographic_parity_ratio(y_t, y_p, sensitive_features=a_arr))

    eo_tpr_diff = float(true_positive_rate_difference(y_t, y_p, sensitive_features=a_arr))
    eo_fpr_diff = float(false_positive_rate_difference(y_t, y_p, sensitive_features=a_arr))
    eo_diff = float(equalized_odds_difference(y_t, y_p, sensitive_features=a_arr))

    subgroup_metrics: dict[str, dict[str, Any]] = {}
    tpr_by_group: dict[int, float] = {}
    tpr_drops: list[float] = []

    for g_raw in sorted(mf.by_group.index.tolist()):
        g_code = int(g_raw)
        g_label = GENDER_LABELS.get(g_code, f"Group_{g_code}")
        row = mf.by_group.loc[g_raw]
        g_tpr = float(row["tpr"])
        g_fpr = float(row["fpr"])
        g_sel = float(row["selection_rate"])
        g_cnt = int(row["count"])
        tpr_by_group[g_code] = g_tpr

        if baseline_tpr_by_group is not None and g_code in baseline_tpr_by_group:
            delta_vs_base = g_tpr - float(baseline_tpr_by_group[g_code])
            tpr_drops.append(max(0.0, float(baseline_tpr_by_group[g_code]) - g_tpr))
        else:
            delta_vs_base = 0.0

        subgroup_metrics[g_label] = {
            "gender_code": g_code,
            "label": g_label,
            "count": g_cnt,
            "selection_rate": round(g_sel, 6),
            "tpr": round(g_tpr, 6),
            "fpr": round(g_fpr, 6),
            "tpr_delta_vs_baseline": round(delta_vs_base, 6),
        }

    max_tpr_drop = float(max(tpr_drops)) if tpr_drops else 0.0

    return {
        "accuracy": round(acc, 6),
        "precision_dropout": round(prec, 6),
        "recall_dropout": round(rec, 6),
        "f1_score": round(f1, 6),
        "roc_auc": round(auc, 6),
        "caseload_flagged": caseload_flagged,
        "caseload_pct": round(caseload_pct, 6),
        "dp_diff": round(dp_diff, 6),
        "disparate_impact": round(disparate_impact, 6),
        "eo_tpr_diff": round(eo_tpr_diff, 6),
        "eo_fpr_diff": round(eo_fpr_diff, 6),
        "eo_diff": round(eo_diff, 6),
        "max_tpr_drop": round(max_tpr_drop, 6),
        "tpr_by_group": tpr_by_group,
        "subgroup_metrics": subgroup_metrics,
    }


def compute_dimension_audit(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    group_values: pd.Series | np.ndarray,
    group_labels: dict[int, str],
    baseline_tpr_by_group: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Menghitung metrik keadilan komprehensif untuk dimensi audit tambahan (Usia/Displaced/Gender)."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    g_arr = np.asarray(group_values, dtype=int)

    mf = MetricFrame(
        metrics={
            "count": count,
            "selection_rate": selection_rate,
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
        },
        y_true=y_t,
        y_pred=y_p,
        sensitive_features=g_arr,
    )

    dp_diff = float(demographic_parity_difference(y_t, y_p, sensitive_features=g_arr))
    disparate_impact = (
        0.0
        if np.sum(y_p == 1) == 0
        else float(demographic_parity_ratio(y_t, y_p, sensitive_features=g_arr))
    )
    eo_tpr_diff = float(true_positive_rate_difference(y_t, y_p, sensitive_features=g_arr))
    eo_fpr_diff = float(false_positive_rate_difference(y_t, y_p, sensitive_features=g_arr))
    eo_diff = float(equalized_odds_difference(y_t, y_p, sensitive_features=g_arr))

    subgroups: dict[str, dict[str, Any]] = {}
    tpr_by_group: dict[int, float] = {}
    tpr_drops: list[float] = []

    for g_raw in sorted(mf.by_group.index.tolist()):
        g_code = int(g_raw)
        g_label = group_labels.get(g_code, f"Group_{g_code}")
        row = mf.by_group.loc[g_raw]
        g_tpr = float(row["tpr"])
        g_fpr = float(row["fpr"])
        g_sel = float(row["selection_rate"])
        g_cnt = int(row["count"])
        tpr_by_group[g_code] = g_tpr

        if baseline_tpr_by_group is not None and g_code in baseline_tpr_by_group:
            delta_vs_base = g_tpr - float(baseline_tpr_by_group[g_code])
            tpr_drops.append(max(0.0, float(baseline_tpr_by_group[g_code]) - g_tpr))
        else:
            delta_vs_base = 0.0

        subgroups[g_label] = {
            "group_code": g_code,
            "label": g_label,
            "count": g_cnt,
            "selection_rate": round(g_sel, 6),
            "tpr": round(g_tpr, 6),
            "fpr": round(g_fpr, 6),
            "tpr_delta_vs_baseline": round(delta_vs_base, 6),
        }

    return {
        "dp_diff": round(dp_diff, 6),
        "disparate_impact": round(disparate_impact, 6),
        "eo_tpr_diff": round(eo_tpr_diff, 6),
        "eo_fpr_diff": round(eo_fpr_diff, 6),
        "eo_diff": round(eo_diff, 6),
        "max_tpr_drop": round(float(max(tpr_drops)) if tpr_drops else 0.0, 6),
        "tpr_by_group": tpr_by_group,
        "subgroups": subgroups,
    }


def compute_bootstrap_ci(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    sensitive_features: pd.Series | np.ndarray,
    n_bootstrap: int = BOOTSTRAP_N_RESAMPLES,
    random_state: int = RANDOM_SEED,
) -> dict[str, float]:
    """Menghitung Bootstrap 95% CI untuk eo_tpr_diff dan recall_dropout secara deterministik."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    a_arr = np.asarray(sensitive_features, dtype=int)

    n_samples = len(y_t)
    groups = np.unique(a_arr)
    rng = np.random.default_rng(random_state)

    eo_tpr_samples: list[float] = []
    recall_samples: list[float] = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_samples, size=n_samples)
        y_b = y_t[idx]
        p_b = y_p[idx]
        a_b = a_arr[idx]

        # Pastikan kedua subkelompok memiliki minimal satu kasus positif aktual
        if any(np.sum((a_b == g) & (y_b == 1)) == 0 for g in groups):
            continue

        tprs = [
            float(np.sum((a_b == g) & (y_b == 1) & (p_b == 1)) / np.sum((a_b == g) & (y_b == 1)))
            for g in groups
        ]
        eo_tpr_samples.append(max(tprs) - min(tprs))
        recall_samples.append(float(np.sum((y_b == 1) & (p_b == 1)) / np.sum(y_b == 1)))

    if len(eo_tpr_samples) < 100:
        raise ValueError(
            f"Sampel bootstrap valid terlalu sedikit ({len(eo_tpr_samples)}) untuk menghitung 95% CI."
        )

    eo_low, eo_high = np.percentile(eo_tpr_samples, [2.5, 97.5])
    rec_low, rec_high = np.percentile(recall_samples, [2.5, 97.5])

    return {
        "eo_tpr_ci_low": round(float(eo_low), 6),
        "eo_tpr_ci_high": round(float(eo_high), 6),
        "recall_ci_low": round(float(rec_low), 6),
        "recall_ci_high": round(float(rec_high), 6),
    }
