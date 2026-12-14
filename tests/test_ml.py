"""Pengujian otomatis integritas pipeline ML, fairness, dan kontrak artefak FairEdu Auditor."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
import shap
from lightgbm import LGBMClassifier

from ml.config import (
    ACTIVE_MODEL_PATH,
    AUDIT_METRICS_PATH,
    BASELINE_MODEL_PATH,
    COMPARISON_SAMPLES_PATH,
    CONFIG_FILE_PATH,
    FEATURE_SCHEMA_PATH,
    MACRO_COLUMNS,
    PROJECT_ROOT,
    SEED_CSV_PATH,
    SELECTED_FEATURES,
    SENSITIVE_COLUMN,
)
from ml.ethics_gate import evaluate_ethics_gate, select_candidate_on_validation
from ml.preprocessing import filter_and_select_features
from ml.reweighing import compute_reweighing_weights


def _load_seed_and_schema() -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Memuat data seed beku dan skema fitur dari disk secara offline."""
    seed_df = pd.read_csv(SEED_CSV_PATH)
    schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    return seed_df, schema


def _make_gate_metrics(
    *,
    eo_tpr_diff: float = 0.04,
    recall_dropout: float = 0.80,
    precision_dropout: float = 0.82,
    caseload_pct: float = 0.38,
    tpr_by_group: dict[int, float] | None = None,
    dp_diff: float = 0.08,
    disparate_impact: float = 0.85,
    eo_fpr_diff: float = 0.04,
) -> dict[str, Any]:
    """Membuat kamus metrik titik sintetik untuk pengujian unit Gerbang Etika."""
    return {
        "eo_tpr_diff": eo_tpr_diff,
        "recall_dropout": recall_dropout,
        "precision_dropout": precision_dropout,
        "caseload_pct": caseload_pct,
        "dp_diff": dp_diff,
        "disparate_impact": disparate_impact,
        "eo_fpr_diff": eo_fpr_diff,
        "tpr_by_group": tpr_by_group if tpr_by_group is not None else {0: 0.78, 1: 0.82},
    }


def test_reweighing_weights_exact_sum_and_non_empty_cells() -> None:
    """Memastikan bobot Reweighing positif, rata-rata 1.0, sesuai rumus, dan menolak sel kosong."""
    seed_df, _ = _load_seed_and_schema()
    train_df = seed_df.loc[seed_df["split_group"] == "train"]
    y_train = train_df["actual_label"].to_numpy(dtype=int)
    a_train = train_df["gender_group"].to_numpy(dtype=int)

    weights = compute_reweighing_weights(y_train, a_train)
    assert weights.shape == (2541,)
    assert np.all(weights > 0.0)
    assert np.isclose(float(np.mean(weights)), 1.0, atol=1e-12)
    assert np.isclose(float(np.sum(weights)), float(len(y_train)), atol=1e-9)

    n_total = len(y_train)
    for a_val in (0, 1):
        for y_val in (0, 1):
            mask_ay = (a_train == a_val) & (y_train == y_val)
            p_a = float(np.sum(a_train == a_val)) / n_total
            p_y = float(np.sum(y_train == y_val)) / n_total
            p_ay = float(np.sum(mask_ay)) / n_total
            expected_w = (p_a * p_y) / p_ay
            assert np.allclose(weights[mask_ay], expected_w, atol=1e-12)

    # Uji penolakan sel kosong: hilangkan kombinasi (Gender=0, Target=1)
    y_missing_cell = np.array([0, 0, 0, 1, 1])
    a_missing_cell = np.array([0, 0, 1, 1, 1])
    with pytest.raises(ValueError, match="Sel kosong"):
        compute_reweighing_weights(y_missing_cell, a_missing_cell)

    # Uji penolakan apabila seluruh kelas target hilang
    y_single_class = np.array([0, 0, 0, 0])
    a_both_groups = np.array([0, 0, 1, 1])
    with pytest.raises(ValueError, match="Sel kosong"):
        compute_reweighing_weights(y_single_class, a_both_groups)


def test_sensitive_feature_excluded_from_X() -> None:
    """Memverifikasi Gender, makroekonomi, Semester 2, dan Enrolled diisolasi dari matriks X."""
    seed_df, schema = _load_seed_and_schema()

    assert SENSITIVE_COLUMN not in SELECTED_FEATURES
    assert SENSITIVE_COLUMN not in [item["column_name"] for item in schema]

    active_model: LGBMClassifier = joblib.load(ACTIVE_MODEL_PATH)
    baseline_model: LGBMClassifier = joblib.load(BASELINE_MODEL_PATH)
    assert SENSITIVE_COLUMN not in list(active_model.feature_name_)
    assert SENSITIVE_COLUMN not in list(baseline_model.feature_name_)

    X_train = seed_df.loc[seed_df["split_group"] == "train", SELECTED_FEATURES]
    X_val = seed_df.loc[seed_df["split_group"] == "val", SELECTED_FEATURES]
    X_test = seed_df.loc[seed_df["split_group"] == "test", SELECTED_FEATURES]
    assert (len(X_train), len(X_val), len(X_test)) == (2541, 544, 545)
    for mat in (X_train, X_val, X_test):
        assert SENSITIVE_COLUMN not in mat.columns

    # Uji fungsi filter_and_select_features dengan dataframe sintetik berisi kolom leakage
    synth_rows = seed_df.iloc[:6][SELECTED_FEATURES].copy()
    synth_rows[SENSITIVE_COLUMN] = [0, 1, 0, 1, 0, 1]
    for macro_col in MACRO_COLUMNS:
        synth_rows[macro_col] = 1.0
    synth_rows["Curricular units 2nd sem (grade)"] = 12.0
    synth_y = pd.Series(["Dropout", "Graduate", "Enrolled", "Dropout", "Graduate", "Enrolled"])

    X_clean, y_clean, gender_clean = filter_and_select_features(synth_rows, synth_y)
    assert len(X_clean) == 4
    assert y_clean.tolist() == [1, 0, 1, 0]
    assert gender_clean.tolist() == [0, 1, 1, 0]
    assert list(X_clean.columns) == SELECTED_FEATURES
    assert SENSITIVE_COLUMN not in X_clean.columns
    for macro_col in MACRO_COLUMNS:
        assert macro_col not in X_clean.columns
    assert "Curricular units 2nd sem (grade)" not in X_clean.columns


def test_feature_schema_matches_X_columns() -> None:
    """Memvalidasi urutan, nama kolom, batas Train Set, dan constraint feature_schema.json."""
    seed_df, schema = _load_seed_and_schema()
    audit = json.loads(AUDIT_METRICS_PATH.read_text(encoding="utf-8"))
    active_model: LGBMClassifier = joblib.load(ACTIVE_MODEL_PATH)
    baseline_model: LGBMClassifier = joblib.load(BASELINE_MODEL_PATH)

    schema_cols = [item["column_name"] for item in schema]
    assert len(schema_cols) == 10
    assert schema_cols == SELECTED_FEATURES
    normalized_schema_cols = [c.replace(" ", "_") for c in schema_cols]
    assert active_model.n_features_in_ == 10
    assert normalized_schema_cols == [str(c) for c in active_model.feature_names_in_]
    assert normalized_schema_cols == list(active_model.feature_name_)
    assert active_model.booster_.pandas_categorical == []
    assert baseline_model.booster_.pandas_categorical == []

    # Verifikasi tipe numerik pada seluruh kolom X serta perilaku int64 vs pandas.Categorical
    X_test_sample = seed_df.loc[seed_df["split_group"] == "test", schema_cols].iloc[:3].copy()
    for col in schema_cols:
        assert pd.api.types.is_numeric_dtype(seed_df[col]), f"Kolom {col} wajib bertipe numerik."

    binary_ui_cols = ["Tuition fees up to date", "Scholarship holder", "Debtor"]
    for bcol in binary_ui_cols:
        assert pd.api.types.is_integer_dtype(seed_df[bcol])
        assert set(seed_df[bcol].unique()).issubset({0, 1})

    sample_probs = active_model.predict_proba(X_test_sample)
    assert sample_probs.shape == (3, 2)

    X_cat_invalid = X_test_sample.copy()
    for bcol in binary_ui_cols:
        X_cat_invalid[bcol] = X_cat_invalid[bcol].astype("category")
    with pytest.raises(ValueError, match="categorical_feature"):
        active_model.predict_proba(X_cat_invalid)

    assert schema_cols == audit["feature_names"]

    # Verifikasi label_id bebas dari istilah "UKT" dan "SKS/"
    label_by_col = {item["column_name"]: item["label_id"] for item in schema}
    assert (
        label_by_col["Curricular units 1st sem (approved)"]
        == "Jumlah Mata Kuliah (Unit Kurikulum) Lulus Semester 1"
    )
    assert (
        label_by_col["Curricular units 1st sem (enrolled)"]
        == "Jumlah Mata Kuliah (Unit Kurikulum) Diambil Semester 1"
    )
    assert (
        label_by_col["Tuition fees up to date"]
        == "Status Pembayaran Biaya Kuliah Tepat Waktu"
    )
    for lbl in label_by_col.values():
        assert "UKT" not in lbl
        assert "SKS/" not in lbl

    # Kolom fitur pada seed CSV tepat berada di antara row_index dan gender_group
    seed_feature_cols = [
        c
        for c in seed_df.columns
        if c not in {"row_index", "gender_group", "actual_label", "split_group"}
    ]
    assert seed_feature_cols == schema_cols

    train_df = seed_df.loc[seed_df["split_group"] == "train"]
    required_keys = {
        "column_name",
        "label_id",
        "dtype",
        "min",
        "max",
        "default_value",
        "options",
        "constraint_note",
    }
    for item in schema:
        assert required_keys.issubset(item.keys())
        col = item["column_name"]
        if item["dtype"] in {"int", "category"}:
            assert item["min"] == int(train_df[col].min())
            assert item["max"] == int(train_df[col].max())
        else:
            assert item["min"] == round(float(train_df[col].min()), 4)
            assert item["max"] == round(float(train_df[col].max()), 4)

        if col in {
            "Curricular units 1st sem (approved)",
            "Curricular units 1st sem (enrolled)",
        }:
            assert (
                item["constraint_note"]
                == "Curricular units 1st sem (approved) <= Curricular units 1st sem (enrolled)"
            )


def test_determinism_active_model() -> None:
    """Memastikan output predict_proba active_model identik pada 100 kali inferensi berulang."""
    seed_df, schema = _load_seed_and_schema()
    feature_cols = [item["column_name"] for item in schema]
    X_test = seed_df.loc[seed_df["split_group"] == "test", feature_cols]

    active_model: LGBMClassifier = joblib.load(ACTIVE_MODEL_PATH)
    assert isinstance(active_model, LGBMClassifier)

    reference_probs = active_model.predict_proba(X_test)
    for run_idx in range(100):
        current_probs = active_model.predict_proba(X_test)
        assert np.array_equal(reference_probs, current_probs), (
            f"Inferensi tidak deterministik pada iterasi ke-{run_idx + 1}"
        )


def test_tree_shap_compatibility() -> None:
    """Memastikan shap.TreeExplainer menerima DataFrame berspasi dan mengembalikan 2D (N, 10)."""
    seed_df, schema = _load_seed_and_schema()
    feature_cols = [item["column_name"] for item in schema]
    X_slice = seed_df.loc[seed_df["split_group"] == "test", feature_cols].iloc[:20].copy()

    assert isinstance(X_slice, pd.DataFrame)
    assert list(X_slice.columns) == feature_cols
    assert any(" " in col for col in X_slice.columns)

    single_row_dict = {col: X_slice.iloc[0][col] for col in feature_cols}
    X_single = pd.DataFrame([single_row_dict], columns=feature_cols)

    for model_path in (ACTIVE_MODEL_PATH, BASELINE_MODEL_PATH):
        model: LGBMClassifier = joblib.load(model_path)
        explainer = shap.TreeExplainer(model)
        sv1 = explainer.shap_values(X_slice)
        sv2 = explainer.shap_values(X_slice)

        assert isinstance(sv1, np.ndarray)
        assert sv1.shape == (20, 10)
        assert np.all(np.isfinite(sv1))
        assert np.array_equal(sv1, sv2)

        sv_single = explainer.shap_values(X_single)
        assert isinstance(sv_single, np.ndarray)
        assert sv_single.shape == (1, 10)
        assert np.all(np.isfinite(sv_single))
        assert np.allclose(sv_single[0], sv1[0], atol=1e-12)


def test_ethics_gate_rejects_high_tpr_gap() -> None:
    """Memastikan Gerbang Etika menolak kandidat saat eo_tpr_diff melebihi 0.08."""
    baseline_tpr = {0: 0.76, 1: 0.85}

    passing = evaluate_ethics_gate(
        _make_gate_metrics(eo_tpr_diff=0.05, recall_dropout=0.80),
        baseline_tpr_by_group=baseline_tpr,
        is_deterministic=True,
    )
    assert passing["passed_all_hard_gates"] is True
    assert passing["gate_status"] == "MEMENUHI_AMBANG"
    assert passing["is_fallback_mode"] is False

    failing = evaluate_ethics_gate(
        _make_gate_metrics(eo_tpr_diff=0.12, recall_dropout=0.82),
        baseline_tpr_by_group=baseline_tpr,
        is_deterministic=True,
    )
    assert failing["passed_all_hard_gates"] is False
    assert failing["gate_status"] == "TIDAK_LOLOS_GERBANG"
    assert failing["is_fallback_mode"] is True
    assert failing["hard_gates"]["gate_1_al_adl_equal_opportunity"]["passed"] is False


def test_ethics_gate_rejects_low_recall() -> None:
    """Memastikan Hard Gate 2 menolak recall < 0.70 serta menjaga batas precision & caseload."""
    baseline_tpr = {0: 0.76, 1: 0.85}

    low_recall = evaluate_ethics_gate(
        _make_gate_metrics(eo_tpr_diff=0.03, recall_dropout=0.65),
        baseline_tpr_by_group=baseline_tpr,
        is_deterministic=True,
    )
    assert low_recall["passed_all_hard_gates"] is False
    assert low_recall["gate_status"] == "TIDAK_LOLOS_GERBANG"
    assert low_recall["is_fallback_mode"] is True
    assert low_recall["hard_gates"]["gate_2_hifz_al_mal_utility_efficiency"]["passed"] is False

    low_precision = evaluate_ethics_gate(
        _make_gate_metrics(eo_tpr_diff=0.03, recall_dropout=0.85, precision_dropout=0.42),
        baseline_tpr_by_group=baseline_tpr,
        is_deterministic=True,
    )
    assert low_precision["passed_all_hard_gates"] is False
    assert low_precision["gate_status"] == "TIDAK_LOLOS_GERBANG"
    assert low_precision["is_fallback_mode"] is True

    high_caseload = evaluate_ethics_gate(
        _make_gate_metrics(eo_tpr_diff=0.03, recall_dropout=0.92, caseload_pct=0.85),
        baseline_tpr_by_group=baseline_tpr,
        is_deterministic=True,
    )
    assert high_caseload["passed_all_hard_gates"] is False
    assert high_caseload["gate_status"] == "TIDAK_LOLOS_GERBANG"
    assert high_caseload["is_fallback_mode"] is True


def test_ethics_gate_anti_leveling_down_and_fallback() -> None:
    """Memastikan penolakan degradasi TPR > 0.05 dan cabang penyelamat Validation Set."""
    baseline_tpr = {0: 0.76, 1: 0.88}

    # eo_tpr_diff rendah (0.02) & recall baik (0.79), tetapi TPR Laki-laki turun 0.08 (> 0.05)
    leveled_down = evaluate_ethics_gate(
        _make_gate_metrics(
            eo_tpr_diff=0.02,
            recall_dropout=0.79,
            tpr_by_group={0: 0.78, 1: 0.80},
        ),
        baseline_tpr_by_group=baseline_tpr,
        is_deterministic=True,
    )
    assert leveled_down["passed_all_hard_gates"] is False
    assert leveled_down["gate_status"] == "TIDAK_LOLOS_GERBANG"
    assert leveled_down["is_fallback_mode"] is True
    assert leveled_down["hard_gates"]["gate_3_la_dharar_anti_leveling_down"]["passed"] is False

    # Uji cabang penyelamat Validation Set saat 0 kandidat memenuhi syarat
    bad_base_metrics = {
        "recall_dropout": 0.60,
        "precision_dropout": 0.80,
        "caseload_pct": 0.30,
        "eo_tpr_diff": 0.12,
        "max_tpr_drop": 0.0,
        "f1_score": 0.68,
    }
    bad_grid_metrics = {
        "recall_dropout": 0.55,
        "precision_dropout": 0.82,
        "caseload_pct": 0.25,
        "eo_tpr_diff": 0.03,
        "max_tpr_drop": 0.10,
        "f1_score": 0.65,
    }
    rescue_result = select_candidate_on_validation(
        candidates=[
            {"model_id": "baseline", "scenario": "baseline", "val_metrics": bad_base_metrics},
            {"model_id": "gridsearch_0", "scenario": "gridsearch", "val_metrics": bad_grid_metrics},
        ],
        baseline_val_tpr_by_group={0: 0.55, 1: 0.67},
    )
    assert rescue_result["has_eligible_candidate"] is False
    assert rescue_result["primary_candidate"] is None
    assert rescue_result["fallback_candidate"]["model_id"] == "baseline"
    assert rescue_result["is_fallback_mode"] is True
    assert rescue_result["gate_status"] == "TIDAK_LOLOS_GERBANG"


def test_handoff_artifacts_sha256_and_json_contract() -> None:
    """Memverifikasi kelengkapan 5 berkas handoff, SHA-256 hash, dan kontrak JSON website."""
    required_paths = [
        FEATURE_SCHEMA_PATH,
        SEED_CSV_PATH,
        ACTIVE_MODEL_PATH,
        BASELINE_MODEL_PATH,
        AUDIT_METRICS_PATH,
        COMPARISON_SAMPLES_PATH,
        PROJECT_ROOT / "requirements.txt",
    ]
    for path in required_paths:
        assert path.exists(), f"Berkas wajib tidak ditemukan: {path}"

    audit = json.loads(AUDIT_METRICS_PATH.read_text(encoding="utf-8"))
    hasher = hashlib.sha256()
    for p in (ACTIVE_MODEL_PATH, SEED_CSV_PATH, CONFIG_FILE_PATH):
        hasher.update(p.read_bytes())
    assert hasher.hexdigest() == audit["artifact_hash"]

    expected_top_keys = {
        "timestamp",
        "random_seed",
        "artifact_hash",
        "is_fallback_mode",
        "gate_status",
        "active_model_name",
        "feature_names",
        "gender_mapping",
        "temporal_validity_note",
        "proxy_disclaimer",
        "shap_contract",
        "runtime_environment",
        "accuracy",
        "precision_dropout",
        "recall_dropout",
        "recall_ci_low",
        "recall_ci_high",
        "f1_score",
        "roc_auc",
        "caseload_flagged",
        "caseload_pct",
        "dp_diff",
        "disparate_impact",
        "eo_tpr_diff",
        "eo_tpr_ci_low",
        "eo_tpr_ci_high",
        "eo_fpr_diff",
        "eo_diff",
        "gate_details",
        "model_comparison",
        "subgroup_metrics",
    }
    assert expected_top_keys.issubset(audit.keys())
    assert audit["temporal_validity_note"] not in audit["proxy_disclaimer"]
    assert (PROJECT_ROOT / ".python-version").read_text(encoding="utf-8").strip() == "3.13.2"

    for scenario_key in ("baseline", "reweighing", "gridsearch"):
        entry = audit["model_comparison"][scenario_key]
        for metric_key in (
            "caseload_flagged",
            "caseload_pct",
            "dp_diff",
            "disparate_impact",
            "eo_fpr_diff",
            "eo_tpr_ci_low",
            "eo_tpr_ci_high",
            "recall_ci_low",
            "recall_ci_high",
            "subgroups",
            "subgroup_metrics",
        ):
            assert metric_key in entry, f"Kunci {metric_key} hilang pada model_comparison[{scenario_key}]"
        assert set(entry["subgroups"].keys()) == {"Perempuan", "Laki-laki"}

    comp = json.loads(COMPARISON_SAMPLES_PATH.read_text(encoding="utf-8"))
    assert isinstance(comp, list)
    assert 0 <= len(comp) <= 5

    # Validasi kontrak Opsi B: multi_dimensional_audit & cv_selection_summary
    val_sel = audit["gate_details"]["validation_selection"]
    assert "cv_selection_summary" in val_sel
    assert len(val_sel["cv_selection_summary"]) >= 7

    multi_dim = audit["multi_dimensional_audit"]
    assert set(multi_dim.keys()) == {"gender", "age_group", "displaced"}
    for dim_key in ("gender", "age_group", "displaced"):
        dim_entry = multi_dim[dim_key]
        assert {"dimension_label", "baseline", "active"}.issubset(dim_entry.keys())
        assert "subgroups" in dim_entry["active"]
        assert len(dim_entry["active"]["subgroups"]) == 2


def test_tunable_reweighing_alpha_and_validation() -> None:
    """Memastikan parameter alpha pada compute_reweighing_weights menormalkan rata-rata ke 1.0."""
    seed_df, _ = _load_seed_and_schema()
    train_df = seed_df.loc[seed_df["split_group"] == "train"]
    y_train = train_df["actual_label"].to_numpy(dtype=int)
    a_train = train_df["gender_group"].to_numpy(dtype=int)

    w_a2 = compute_reweighing_weights(y_train, a_train, alpha=2.0)
    assert w_a2.shape == (2541,)
    assert np.all(w_a2 > 0.0)
    assert np.isclose(float(np.mean(w_a2)), 1.0, atol=1e-12)

    for bad_alpha in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="alpha"):
            compute_reweighing_weights(y_train, a_train, alpha=bad_alpha)
