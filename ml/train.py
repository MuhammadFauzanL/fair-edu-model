"""Skrip orkestrasi pelatihan 3 skenario model, seleksi Validation, Gerbang Etika, dan artefak handoff."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from fairlearn.metrics import true_positive_rate_difference
from fairlearn.reductions import GridSearch, TruePositiveRateParity
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from ml.config import (
    ACTIVE_MODEL_PATH,
    AGE_ADULT_THRESHOLD,
    AGE_GROUP_LABELS,
    ARTIFACTS_DIR,
    AUDIT_METRICS_PATH,
    BASELINE_MODEL_PATH,
    BOOTSTRAP_N_RESAMPLES,
    COMPARISON_SAMPLES_PATH,
    CONFIG_FILE_PATH,
    CROSS_COLUMN_CONSTRAINTS,
    CV_N_SPLITS,
    DATA_DIR,
    DISPLACED_COLUMN,
    DISPLACED_LABELS,
    DISPLACED_UCI_METADATA_DESC,
    FEATURE_SCHEMA_PATH,
    FEATURE_UI_SPECS,
    FINANCIAL_TEMPORAL_NOTE,
    GENDER_LABELS,
    GENDER_UCI_METADATA_DESC,
    GRIDSEARCH_GRID_SIZE,
    LGBM_PARAMS,
    LGBM_REGULARIZED_PARAMS,
    MAX_CASELOAD_PCT,
    MAX_TPR_DROP,
    MIN_PRECISION,
    MIN_RECALL,
    PROXY_DISCLAIMER,
    RANDOM_SEED,
    REWEIGHING_ALPHAS,
    SEED_CSV_PATH,
    SELECTED_FEATURES,
)
from ml.ethics_gate import evaluate_ethics_gate, select_candidate_on_validation
from ml.metrics import compute_bootstrap_ci, compute_dimension_audit, compute_point_metrics
from ml.preprocessing import (
    PreparedDataset,
    load_and_prepare_dataset,
    save_feature_schema,
    save_seed_csv,
)
from ml.reweighing import compute_reweighing_weights


def _predict_binary_and_prob(
    estimator: LGBMClassifier, X: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Menghasilkan prediksi biner dan probabilitas kelas Dropout (Y=1)."""
    y_prob = np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
    y_pred = np.asarray(estimator.predict(X), dtype=int)
    return y_pred, y_prob


def _check_determinism(
    estimator: LGBMClassifier, X: pd.DataFrame, n_repeats: int = 10
) -> bool:
    """Memastikan output predict_proba identik secara bitwise pada pemanggilan berulang."""
    ref = np.asarray(estimator.predict_proba(X), dtype=float)
    for _ in range(n_repeats - 1):
        curr = np.asarray(estimator.predict_proba(X), dtype=float)
        if not np.array_equal(ref, curr):
            return False
    return True


def _extract_positive_shap_values(explainer: shap.TreeExplainer, X_rows: pd.DataFrame) -> np.ndarray:
    """Mengekstrak matriks SHAP kelas positif (Dropout=1) secara defensif untuk berbagai versi SHAP."""
    raw_sv = explainer.shap_values(X_rows)
    if isinstance(raw_sv, list):
        arr = np.asarray(raw_sv[1] if len(raw_sv) > 1 else raw_sv[0], dtype=float)
    else:
        arr = np.asarray(raw_sv, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]

    if arr.ndim != 2 or arr.shape[0] != len(X_rows) or arr.shape[1] != X_rows.shape[1]:
        raise ValueError(
            f"Bentuk output SHAP tidak sesuai: {arr.shape}, diharapkan ({len(X_rows)}, {X_rows.shape[1]})."
        )
    if np.isnan(arr).any():
        raise ValueError("Nilai NaN terdeteksi pada output shap.TreeExplainer.")
    return arr


def _top_k_shap_items(
    shap_row: np.ndarray,
    feature_row: pd.Series,
    feature_names: list[str],
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Mengambil top-k fitur berdasarkan magnitudo absolut nilai SHAP."""
    ranked_indices = sorted(
        range(len(feature_names)),
        key=lambda idx: (-abs(float(shap_row[idx])), feature_names[idx]),
    )[:top_k]

    items: list[dict[str, Any]] = []
    for idx in ranked_indices:
        col = feature_names[idx]
        spec = FEATURE_UI_SPECS[col]
        raw_val = feature_row[col]
        val_native: int | float = (
            int(raw_val) if spec["dtype"] in {"int", "category"} else round(float(raw_val), 6)
        )
        items.append(
            {
                "feature": col,
                "label_id": spec["label_id"],
                "feature_value": val_native,
                "shap_value": round(float(shap_row[idx]), 6),
            }
        )
    return items


def _build_comparison_samples(
    baseline_model: LGBMClassifier,
    active_model: LGBMClassifier,
    X_test: pd.DataFrame,
    test_row_indices: np.ndarray,
    max_samples: int = 5,
) -> list[dict[str, Any]]:
    """Menyusun 0 hingga 5 profil Test Set yang mengalami perubahan prediksi."""
    base_pred, base_prob = _predict_binary_and_prob(baseline_model, X_test)
    act_pred, act_prob = _predict_binary_and_prob(active_model, X_test)

    flip_positions = np.where(base_pred != act_pred)[0]
    if len(flip_positions) == 0:
        return []

    sorted_positions = sorted(
        flip_positions.tolist(),
        key=lambda pos: (
            -abs(float(act_prob[pos] - base_prob[pos])),
            int(test_row_indices[pos]),
        ),
    )[:max_samples]

    X_flips = X_test.iloc[sorted_positions]
    base_shap = _extract_positive_shap_values(shap.TreeExplainer(baseline_model), X_flips)
    act_shap = _extract_positive_shap_values(shap.TreeExplainer(active_model), X_flips)

    samples: list[dict[str, Any]] = []
    for local_i, pos in enumerate(sorted_positions):
        row_series = X_test.iloc[pos]
        input_features: dict[str, int | float] = {}
        for col in SELECTED_FEATURES:
            dtype = FEATURE_UI_SPECS[col]["dtype"]
            input_features[col] = (
                int(row_series[col])
                if dtype in {"int", "category"}
                else round(float(row_series[col]), 6)
            )

        samples.append(
            {
                "sample_id": int(test_row_indices[pos]),
                "input_features": input_features,
                "baseline_prediction": int(base_pred[pos]),
                "baseline_risk_prob": round(float(base_prob[pos]), 6),
                "active_prediction": int(act_pred[pos]),
                "active_risk_prob": round(float(act_prob[pos]), 6),
                "baseline_top_shap": _top_k_shap_items(
                    base_shap[local_i], row_series, SELECTED_FEATURES, top_k=4
                ),
                "active_top_shap": _top_k_shap_items(
                    act_shap[local_i], row_series, SELECTED_FEATURES, top_k=4
                ),
            }
        )
    return samples


def compute_artifact_hash(paths: list[Path]) -> str:
    """Menghitung SHA-256 dari penggabungan byte array berurutan beberapa berkas."""
    hasher = hashlib.sha256()
    for p in paths:
        hasher.update(p.read_bytes())
    return hasher.hexdigest()


def _format_comparison_entry(
    model_id: str,
    test_metrics: dict[str, Any],
    bootstrap_ci: dict[str, float] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Menyusun entri ringkas metrik Test Set lengkap untuk tabel perbandingan 3 model."""
    entry: dict[str, Any] = {
        "model_id": model_id,
        "accuracy": test_metrics["accuracy"],
        "precision_dropout": test_metrics["precision_dropout"],
        "recall_dropout": test_metrics["recall_dropout"],
        "f1_score": test_metrics["f1_score"],
        "roc_auc": test_metrics["roc_auc"],
        "caseload_flagged": test_metrics["caseload_flagged"],
        "caseload_pct": test_metrics["caseload_pct"],
        "dp_diff": test_metrics["dp_diff"],
        "disparate_impact": test_metrics["disparate_impact"],
        "eo_tpr_diff": test_metrics["eo_tpr_diff"],
        "eo_fpr_diff": test_metrics["eo_fpr_diff"],
        "eo_diff": test_metrics["eo_diff"],
        "max_tpr_drop": test_metrics["max_tpr_drop"],
        "subgroups": test_metrics["subgroup_metrics"],
        "subgroup_metrics": test_metrics["subgroup_metrics"],
    }
    if bootstrap_ci is not None:
        entry.update(
            {
                "eo_tpr_ci_low": bootstrap_ci["eo_tpr_ci_low"],
                "eo_tpr_ci_high": bootstrap_ci["eo_tpr_ci_high"],
                "recall_ci_low": bootstrap_ci["recall_ci_low"],
                "recall_ci_high": bootstrap_ci["recall_ci_high"],
            }
        )
    if extra:
        entry.update(extra)
    return entry


def _evaluate_train_cv(
    model_id: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    a_train: pd.Series,
    params: dict[str, Any],
    *,
    alpha: float | None = None,
    is_regularized: bool = False,
) -> dict[str, Any]:
    """Menjalankan 5-Fold Stratified Cross-Validation murni pada Train Set."""
    y_arr = y_train.to_numpy(dtype=int)
    a_arr = a_train.to_numpy(dtype=int)
    strata = y_arr * 2 + a_arr
    skf = StratifiedKFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=RANDOM_SEED)

    oof_pred = np.zeros(len(y_arr), dtype=int)
    fold_gaps: list[float] = []
    for tr_idx, va_idx in skf.split(X_train, strata):
        est = LGBMClassifier(**params)
        if alpha is not None:
            w_fold = compute_reweighing_weights(y_arr[tr_idx], a_arr[tr_idx], alpha=alpha)
            est.fit(X_train.iloc[tr_idx], y_arr[tr_idx], sample_weight=w_fold)
        else:
            est.fit(X_train.iloc[tr_idx], y_arr[tr_idx])
        fold_pred = np.asarray(est.predict(X_train.iloc[va_idx]), dtype=int)
        oof_pred[va_idx] = fold_pred
        fold_gaps.append(
            float(true_positive_rate_difference(y_arr[va_idx], fold_pred, sensitive_features=a_arr[va_idx]))
        )

    return {
        "model_id": model_id,
        "alpha": alpha,
        "is_regularized": is_regularized,
        "cv_eo_tpr_diff": round(
            float(true_positive_rate_difference(y_arr, oof_pred, sensitive_features=a_arr)), 6
        ),
        "cv_eo_tpr_std": round(float(np.std(fold_gaps)), 6),
        "cv_recall": round(float(recall_score(y_arr, oof_pred, zero_division=0)), 6),
        "cv_precision": round(float(precision_score(y_arr, oof_pred, zero_division=0)), 6),
        "cv_f1": round(float(f1_score(y_arr, oof_pred, zero_division=0)), 6),
    }


def _strip_internal_audit_keys(dim_audit: dict[str, Any]) -> dict[str, Any]:
    """Menghapus kunci internal bertipe int (tpr_by_group) sebelum serialisasi JSON."""
    return {k: v for k, v in dim_audit.items() if k != "tpr_by_group"}


def run_training_pipeline() -> dict[str, Any]:
    """Menjalankan pelatihan end-to-end dan menghasilkan 5 berkas handoff wajib."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Prapemrosesan, verifikasi metadata Gender UCI, split beku, dan simpan seed & schema
    dataset: PreparedDataset = load_and_prepare_dataset()
    save_seed_csv(dataset.seed_df, SEED_CSV_PATH)
    save_feature_schema(dataset.feature_schema, FEATURE_SCHEMA_PATH)

    # 2. Pelatihan 3 Skenario Model di Train Set + 5-Fold Stratified CV
    baseline_model = LGBMClassifier(**LGBM_PARAMS)
    baseline_model.fit(dataset.X_train, dataset.y_train)

    cv_selection_summary: list[dict[str, Any]] = [
        _evaluate_train_cv(
            "baseline",
            dataset.X_train,
            dataset.y_train,
            dataset.a_train,
            LGBM_PARAMS,
            alpha=None,
            is_regularized=False,
        )
    ]

    reweighing_candidates: list[dict[str, Any]] = []

    reweighing_weights_std = compute_reweighing_weights(
        dataset.y_train, dataset.a_train, alpha=1.0
    )
    reweighing_model_std = LGBMClassifier(**LGBM_PARAMS)
    reweighing_model_std.fit(
        dataset.X_train, dataset.y_train, sample_weight=reweighing_weights_std
    )
    cv_std = _evaluate_train_cv(
        "reweighing_std",
        dataset.X_train,
        dataset.y_train,
        dataset.a_train,
        LGBM_PARAMS,
        alpha=1.0,
        is_regularized=False,
    )
    cv_selection_summary.append(cv_std)
    reweighing_candidates.append(
        {
            "model_id": "reweighing_std",
            "scenario": "reweighing",
            "alpha": 1.0,
            "is_regularized": False,
            "cv_metrics": cv_std,
            "estimator": reweighing_model_std,
        }
    )

    for alpha in REWEIGHING_ALPHAS:
        rew_id = f"reweighing_reg_a{alpha:.1f}"
        w_alpha = compute_reweighing_weights(dataset.y_train, dataset.a_train, alpha=alpha)
        rew_est = LGBMClassifier(**LGBM_REGULARIZED_PARAMS)
        rew_est.fit(dataset.X_train, dataset.y_train, sample_weight=w_alpha)
        cv_reg = _evaluate_train_cv(
            rew_id,
            dataset.X_train,
            dataset.y_train,
            dataset.a_train,
            LGBM_REGULARIZED_PARAMS,
            alpha=alpha,
            is_regularized=True,
        )
        cv_selection_summary.append(cv_reg)
        reweighing_candidates.append(
            {
                "model_id": rew_id,
                "scenario": "reweighing",
                "alpha": alpha,
                "is_regularized": True,
                "cv_metrics": cv_reg,
                "estimator": rew_est,
            }
        )

    grid_search = GridSearch(
        estimator=LGBMClassifier(**LGBM_REGULARIZED_PARAMS),
        constraints=TruePositiveRateParity(),
        grid_size=GRIDSEARCH_GRID_SIZE,
    )
    grid_search.fit(dataset.X_train, dataset.y_train, sensitive_features=dataset.a_train)

    if not all(isinstance(p, LGBMClassifier) for p in grid_search.predictors_):
        raise TypeError("Seluruh predictors_ dari GridSearch wajib berupa LGBMClassifier native.")

    # 3. Tahap Validation Set (Seleksi Model & Penetapan Fallback sebelum Test Set)
    base_val_pred, base_val_prob = _predict_binary_and_prob(baseline_model, dataset.X_val)
    base_val_metrics = compute_point_metrics(
        dataset.y_val, base_val_pred, base_val_prob, dataset.a_val
    )
    baseline_val_tpr_by_group = base_val_metrics["tpr_by_group"]
    # Hitung ulang agar tpr_delta_vs_baseline terisi 0.0 secara eksplisit
    base_val_metrics = compute_point_metrics(
        dataset.y_val,
        base_val_pred,
        base_val_prob,
        dataset.a_val,
        baseline_tpr_by_group=baseline_val_tpr_by_group,
    )

    val_candidates: list[dict[str, Any]] = [
        {
            "model_id": "baseline",
            "scenario": "baseline",
            "estimator": baseline_model,
            "val_metrics": base_val_metrics,
        }
    ]

    for rew_cand in reweighing_candidates:
        r_pred, r_prob = _predict_binary_and_prob(rew_cand["estimator"], dataset.X_val)
        r_metrics = compute_point_metrics(
            dataset.y_val,
            r_pred,
            r_prob,
            dataset.a_val,
            baseline_tpr_by_group=baseline_val_tpr_by_group,
        )
        val_candidates.append(
            {
                **rew_cand,
                "val_metrics": r_metrics,
            }
        )

    for idx, predictor in enumerate(grid_search.predictors_):
        g_pred, g_prob = _predict_binary_and_prob(predictor, dataset.X_val)
        g_metrics = compute_point_metrics(
            dataset.y_val,
            g_pred,
            g_prob,
            dataset.a_val,
            baseline_tpr_by_group=baseline_val_tpr_by_group,
        )
        val_candidates.append(
            {
                "model_id": f"gridsearch_{idx}",
                "scenario": "gridsearch",
                "grid_index": idx,
                "estimator": predictor,
                "val_metrics": g_metrics,
            }
        )

    val_selection = select_candidate_on_validation(
        candidates=val_candidates,
        baseline_val_tpr_by_group=baseline_val_tpr_by_group,
    )

    candidates_summary: list[dict[str, Any]] = []
    for cand in val_candidates:
        vm = cand["val_metrics"]
        is_eligible = bool(
            vm["recall_dropout"] >= MIN_RECALL
            and vm["precision_dropout"] >= MIN_PRECISION
            and vm["caseload_pct"] <= MAX_CASELOAD_PCT
            and vm["max_tpr_drop"] <= MAX_TPR_DROP
        )
        candidates_summary.append(
            {
                "model_id": cand["model_id"],
                "scenario": cand["scenario"],
                "eligible": is_eligible,
                "recall_dropout": vm["recall_dropout"],
                "precision_dropout": vm["precision_dropout"],
                "caseload_pct": vm["caseload_pct"],
                "eo_tpr_diff": vm["eo_tpr_diff"],
                "max_tpr_drop": vm["max_tpr_drop"],
                "f1_score": vm["f1_score"],
                "tpr_female": vm["subgroup_metrics"]["Perempuan"]["tpr"],
                "tpr_male": vm["subgroup_metrics"]["Laki-laki"]["tpr"],
            }
        )

    # 4. Tahap Test Set (Evaluasi Satu Kali, Bebas Test Leakage)
    base_test_pred, base_test_prob = _predict_binary_and_prob(baseline_model, dataset.X_test)
    base_test_metrics_raw = compute_point_metrics(
        dataset.y_test, base_test_pred, base_test_prob, dataset.a_test
    )
    baseline_test_tpr_by_group = base_test_metrics_raw["tpr_by_group"]
    base_test_metrics = compute_point_metrics(
        dataset.y_test,
        base_test_pred,
        base_test_prob,
        dataset.a_test,
        baseline_tpr_by_group=baseline_test_tpr_by_group,
    )

    best_rew_cand = val_selection["best_reweighing_candidate"]
    if best_rew_cand is None:
        raise RuntimeError("Skenario Reweighing tidak menghasilkan kandidat sama sekali.")
    rew_test_pred, rew_test_prob = _predict_binary_and_prob(
        best_rew_cand["estimator"], dataset.X_test
    )
    rew_test_metrics = compute_point_metrics(
        dataset.y_test,
        rew_test_pred,
        rew_test_prob,
        dataset.a_test,
        baseline_tpr_by_group=baseline_test_tpr_by_group,
    )

    best_grid_cand = val_selection["best_gridsearch_candidate"]
    if best_grid_cand is None:
        raise RuntimeError("GridSearch tidak menghasilkan kandidat sama sekali.")
    grid_rep_pred, grid_rep_prob = _predict_binary_and_prob(
        best_grid_cand["estimator"], dataset.X_test
    )
    grid_rep_test_metrics = compute_point_metrics(
        dataset.y_test,
        grid_rep_pred,
        grid_rep_prob,
        dataset.a_test,
        baseline_tpr_by_group=baseline_test_tpr_by_group,
    )

    # Evaluasi Gerbang Etika pada Test Set satu kali
    primary_cand = val_selection["primary_candidate"]
    primary_test_summary: dict[str, Any] | None = None

    if not val_selection["has_eligible_candidate"] or primary_cand is None:
        # Cabang penyelamat dari Validation Set
        active_model = baseline_model
        active_model_name = "baseline"
        primary_candidate_name = None
        active_test_pred = base_test_pred
        active_test_metrics = base_test_metrics
        det_ok = _check_determinism(baseline_model, dataset.X_test)
        gate_eval = evaluate_ethics_gate(
            base_test_metrics,
            baseline_test_tpr_by_group,
            is_deterministic=det_ok,
        )
        # Tetap kunci status fallback karena cabang penyelamat aktif di Validation Set
        is_fallback_mode = True
        gate_status = "TIDAK_LOLOS_GERBANG"
        gate_eval["is_fallback_mode"] = True
        gate_eval["gate_status"] = "TIDAK_LOLOS_GERBANG"
        gate_eval["passed_all_hard_gates"] = False
        gate_eval["failure_reasons"] = [val_selection["selection_reason"], *gate_eval["failure_reasons"]]
    else:
        primary_candidate_name = str(primary_cand["model_id"])
        primary_est: LGBMClassifier = primary_cand["estimator"]

        # Gunakan metrik Test Set yang sudah dihitung jika primary_cand adalah salah satu dari 3 skenario,
        # atau hitung tepat sekali untuk kandidat terpilih.
        if primary_candidate_name == "baseline":
            primary_test_pred, primary_test_metrics = base_test_pred, base_test_metrics
        elif primary_candidate_name == best_rew_cand["model_id"]:
            primary_test_pred, primary_test_metrics = rew_test_pred, rew_test_metrics
        elif primary_candidate_name == best_grid_cand["model_id"]:
            primary_test_pred, primary_test_metrics = grid_rep_pred, grid_rep_test_metrics
        else:
            primary_test_pred, primary_test_prob = _predict_binary_and_prob(
                primary_est, dataset.X_test
            )
            primary_test_metrics = compute_point_metrics(
                dataset.y_test,
                primary_test_pred,
                primary_test_prob,
                dataset.a_test,
                baseline_tpr_by_group=baseline_test_tpr_by_group,
            )

        det_ok = _check_determinism(primary_est, dataset.X_test)
        gate_eval = evaluate_ethics_gate(
            primary_test_metrics,
            baseline_test_tpr_by_group,
            is_deterministic=det_ok,
        )

        if gate_eval["passed_all_hard_gates"]:
            active_model = primary_est
            active_model_name = primary_candidate_name
            active_test_pred = primary_test_pred
            active_test_metrics = primary_test_metrics
            is_fallback_mode = False
            gate_status = "MEMENUHI_AMBANG"
        else:
            # Gagal di Test Set -> DILARANG memilih kandidat lain; aktifkan Fallback Baseline
            primary_ci = compute_bootstrap_ci(
                dataset.y_test,
                primary_test_pred,
                dataset.a_test,
                n_bootstrap=BOOTSTRAP_N_RESAMPLES,
                random_state=RANDOM_SEED,
            )
            primary_test_summary = _format_comparison_entry(
                primary_candidate_name,
                primary_test_metrics,
                extra=primary_ci,
            )
            active_model = baseline_model
            active_model_name = "baseline"
            active_test_pred = base_test_pred
            active_test_metrics = base_test_metrics
            is_fallback_mode = True
            gate_status = "TIDAK_LOLOS_GERBANG"

    # 5. Hitung Bootstrap 95% CI pada Test Set untuk model aktif dan 3 skenario perbandingan
    base_test_ci = compute_bootstrap_ci(
        dataset.y_test,
        base_test_pred,
        dataset.a_test,
        n_bootstrap=BOOTSTRAP_N_RESAMPLES,
        random_state=RANDOM_SEED,
    )
    rew_test_ci = compute_bootstrap_ci(
        dataset.y_test,
        rew_test_pred,
        dataset.a_test,
        n_bootstrap=BOOTSTRAP_N_RESAMPLES,
        random_state=RANDOM_SEED,
    )
    grid_rep_test_ci = compute_bootstrap_ci(
        dataset.y_test,
        grid_rep_pred,
        dataset.a_test,
        n_bootstrap=BOOTSTRAP_N_RESAMPLES,
        random_state=RANDOM_SEED,
    )
    active_ci = compute_bootstrap_ci(
        dataset.y_test,
        active_test_pred,
        dataset.a_test,
        n_bootstrap=BOOTSTRAP_N_RESAMPLES,
        random_state=RANDOM_SEED,
    )

    # 6. Simpan artefak model .joblib
    joblib.dump(baseline_model, BASELINE_MODEL_PATH)
    joblib.dump(active_model, ACTIVE_MODEL_PATH)

    # 7. Hitung artifact_hash SHA-256 (active_model.joblib + historical_students_seed.csv + ml/config.py)
    artifact_hash = compute_artifact_hash(
        [ACTIVE_MODEL_PATH, SEED_CSV_PATH, CONFIG_FILE_PATH]
    )

    # 8. Buat artifacts/comparison_samples.json (0 hingga 5 flip cases)
    # Gunakan indeks asli dataset.X_test agar urutan sample_id 1:1 dengan posisi baris X_test
    test_row_indices = dataset.X_test.index.to_numpy(dtype=int)
    comparison_samples = _build_comparison_samples(
        baseline_model=baseline_model,
        active_model=active_model,
        X_test=dataset.X_test,
        test_row_indices=test_row_indices,
        max_samples=5,
    )
    with COMPARISON_SAMPLES_PATH.open("w", encoding="utf-8") as f:
        json.dump(comparison_samples, f, indent=2, ensure_ascii=False)
        f.write("\n")

    # 8b. Audit Multi-Dimensi (Gender, Kelompok Usia, Status Perantau/Displaced) pada Test Set
    if dataset.age_group_test is None or dataset.displaced_test is None:
        raise RuntimeError("Atribut audit tambahan (age_group_test / displaced_test) tidak tersedia.")

    dim_specs = [
        ("gender", "Gender (Atribut Utama)", dataset.a_test, GENDER_LABELS),
        (
            "age_group",
            f"Kelompok Usia (Ambang {AGE_ADULT_THRESHOLD} Tahun)",
            dataset.age_group_test,
            AGE_GROUP_LABELS,
        ),
        ("displaced", "Status Perantau (Displaced)", dataset.displaced_test, DISPLACED_LABELS),
    ]
    multi_dimensional_audit: dict[str, Any] = {}
    for dim_key, dim_label, g_series, g_labels in dim_specs:
        base_dim = compute_dimension_audit(
            dataset.y_test, base_test_pred, g_series, g_labels
        )
        act_dim = compute_dimension_audit(
            dataset.y_test,
            active_test_pred,
            g_series,
            g_labels,
            baseline_tpr_by_group=base_dim["tpr_by_group"],
        )
        multi_dimensional_audit[dim_key] = {
            "dimension_label": dim_label,
            "baseline": _strip_internal_audit_keys(base_dim),
            "active": _strip_internal_audit_keys(act_dim),
        }

    # 9. Susun & simpan artifacts/audit_metrics.json
    gate_details = {
        **gate_eval,
        "validation_selection": {
            "total_candidates": val_selection["total_candidates"],
            "eligible_count": val_selection["eligible_count"],
            "has_eligible_candidate": val_selection["has_eligible_candidate"],
            "primary_candidate_id": primary_candidate_name,
            "best_reweighing_id": best_rew_cand["model_id"],
            "best_gridsearch_id": best_grid_cand["model_id"],
            "fallback_candidate_id": "baseline",
            "selection_reason": val_selection["selection_reason"],
            "cv_selection_summary": cv_selection_summary,
            "candidates_summary": candidates_summary,
            "primary_val_metrics": (
                {
                    k: v
                    for k, v in primary_cand["val_metrics"].items()
                    if k != "tpr_by_group"
                }
                if primary_cand is not None
                else None
            ),
        },
        "primary_candidate_test_summary": primary_test_summary,
    }

    runtime_packages = {
        pkg: importlib.metadata.version(pkg)
        for pkg in (
            "lightgbm",
            "fairlearn",
            "shap",
            "scikit-learn",
            "ucimlrepo",
            "pandas",
            "numpy",
            "scipy",
            "joblib",
        )
    }

    audit_payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "artifact_hash": artifact_hash,
        "is_fallback_mode": is_fallback_mode,
        "gate_status": gate_status,
        "active_model_name": active_model_name,
        "primary_candidate_name": primary_candidate_name,
        "feature_names": SELECTED_FEATURES,
        "cross_column_constraints": CROSS_COLUMN_CONSTRAINTS,
        "gender_mapping": {
            "uci_metadata_description": dataset.uci_gender_description,
            "verified_matches_config": dataset.uci_gender_description == GENDER_UCI_METADATA_DESC,
            "labels": {str(k): v for k, v in GENDER_LABELS.items()},
        },
        "displaced_mapping": {
            "uci_metadata_description": dataset.uci_displaced_description,
            "verified_matches_config": dataset.uci_displaced_description == DISPLACED_UCI_METADATA_DESC,
            "labels": {str(k): v for k, v in DISPLACED_LABELS.items()},
        },
        "age_group_mapping": {
            "threshold_years": AGE_ADULT_THRESHOLD,
            "labels": {str(k): v for k, v in AGE_GROUP_LABELS.items()},
        },
        "temporal_validity_note": FINANCIAL_TEMPORAL_NOTE,
        "proxy_disclaimer": PROXY_DISCLAIMER,
        "shap_contract": {
            "shap_version": runtime_packages["shap"],
            "lightgbm_version": runtime_packages["lightgbm"],
            "explainer_class": "shap.TreeExplainer",
            "output_format": "2D numpy.ndarray shape (N, 10) untuk kelas positif (Dropout = 1)",
            "comparison_samples_count": len(comparison_samples),
            "comparison_samples_allowed_range": "0-5 (array kosong [] diizinkan)",
            "note": (
                f"Dengan shap=={runtime_packages['shap']} + lightgbm=={runtime_packages['lightgbm']}, "
                "TreeExplainer(model).shap_values(X) mengembalikan array 2D (N, 10) untuk kelas positif "
                "(Dropout = 1). Format ini digunakan konsisten saat membuat artifacts/comparison_samples.json."
            ),
        },
        "runtime_environment": {
            "python_version": sys.version.split()[0],
            "required_python": "3.13.x",
            "joblib_compatibility_note": (
                "Backend FastAPI wajib menggunakan Python 3.13.x dan versi pustaka persis "
                "di requirements.txt agar joblib.load() tidak mengalami error deserialisasi."
            ),
            "packages": runtime_packages,
        },
        "accuracy": active_test_metrics["accuracy"],
        "precision_dropout": active_test_metrics["precision_dropout"],
        "recall_dropout": active_test_metrics["recall_dropout"],
        "recall_ci_low": active_ci["recall_ci_low"],
        "recall_ci_high": active_ci["recall_ci_high"],
        "f1_score": active_test_metrics["f1_score"],
        "roc_auc": active_test_metrics["roc_auc"],
        "caseload_flagged": active_test_metrics["caseload_flagged"],
        "caseload_pct": active_test_metrics["caseload_pct"],
        "dp_diff": active_test_metrics["dp_diff"],
        "disparate_impact": active_test_metrics["disparate_impact"],
        "eo_tpr_diff": active_test_metrics["eo_tpr_diff"],
        "eo_tpr_ci_low": active_ci["eo_tpr_ci_low"],
        "eo_tpr_ci_high": active_ci["eo_tpr_ci_high"],
        "eo_fpr_diff": active_test_metrics["eo_fpr_diff"],
        "eo_diff": active_test_metrics["eo_diff"],
        "gate_details": gate_details,
        "model_comparison": {
            "baseline": _format_comparison_entry(
                "baseline",
                base_test_metrics,
                bootstrap_ci=base_test_ci,
                extra={"cv_metrics": cv_selection_summary[0]},
            ),
            "reweighing": _format_comparison_entry(
                str(best_rew_cand["model_id"]),
                rew_test_metrics,
                bootstrap_ci=rew_test_ci,
                extra={
                    "alpha": best_rew_cand.get("alpha", 1.0),
                    "is_regularized": bool(best_rew_cand.get("is_regularized", False)),
                    "cv_metrics": best_rew_cand.get("cv_metrics"),
                },
            ),
            "gridsearch": _format_comparison_entry(
                str(best_grid_cand["model_id"]),
                grid_rep_test_metrics,
                bootstrap_ci=grid_rep_test_ci,
                extra={
                    "selected_grid_index": int(best_grid_cand["grid_index"]),
                    "is_regularized": True,
                },
            ),
        },
        "subgroup_metrics": active_test_metrics["subgroup_metrics"],
        "multi_dimensional_audit": multi_dimensional_audit,
    }

    with AUDIT_METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return audit_payload


def main() -> None:
    """Titik masuk CLI untuk pelatihan dan pembuatan seluruh artefak FairEdu Auditor."""
    audit = run_training_pipeline()
    print("=== PELATIHAN FAIREDU AUDITOR SELESAI ===")
    print(f"Active model      : {audit['active_model_name']}")
    print(f"Primary candidate : {audit['primary_candidate_name']}")
    print(f"Gate status       : {audit['gate_status']}")
    print(f"Fallback mode     : {audit['is_fallback_mode']}")
    print(f"Artifact hash     : {audit['artifact_hash']}")
    print(
        f"Test metrics      : acc={audit['accuracy']:.4f}, prec={audit['precision_dropout']:.4f}, "
        f"rec={audit['recall_dropout']:.4f}, f1={audit['f1_score']:.4f}, "
        f"eo_tpr_diff={audit['eo_tpr_diff']:.4f}, eo_diff={audit['eo_diff']:.4f}"
    )


if __name__ == "__main__":
    main()
