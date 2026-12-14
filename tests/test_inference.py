"""Pengujian simulasi payload JSON (body FastAPI) & error handling pada ml/inference.py."""

from __future__ import annotations

import concurrent.futures
import copy
import json
import os
import subprocess
import sys
import warnings
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from ml.config import AUDIT_METRICS_PATH, FEATURE_SCHEMA_PATH, PROJECT_ROOT, SEED_CSV_PATH
from ml.ethics_gate import evaluate_ethics_gate
from ml.inference import FairEduPredictor, PayloadValidationError


@pytest.fixture(scope="module")
def predictor() -> FairEduPredictor:
    return FairEduPredictor()


@pytest.fixture(scope="module")
def default_payload() -> dict[str, Any]:
    schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    return {item["column_name"]: item["default_value"] for item in schema}


def test_valid_profiles_and_json_serializable_response(
    predictor: FairEduPredictor, default_payload: dict[str, Any]
) -> None:
    """Memastikan profil default, risiko tinggi, risiko rendah, dan batas min/max valid & JSON-safe."""
    high_risk = {
        "Curricular units 1st sem (approved)": 0,
        "Curricular units 1st sem (grade)": 0.0,
        "Curricular units 1st sem (enrolled)": 6,
        "Curricular units 1st sem (evaluations)": 2,
        "Tuition fees up to date": 0,
        "Scholarship holder": 0,
        "Debtor": 1,
        "Admission grade": 105.0,
        "Previous qualification (grade)": 110.0,
        "Age at enrollment": 28,
    }
    low_risk = {
        "Curricular units 1st sem (approved)": 6,
        "Curricular units 1st sem (grade)": 15.5,
        "Curricular units 1st sem (enrolled)": 6,
        "Curricular units 1st sem (evaluations)": 6,
        "Tuition fees up to date": 1,
        "Scholarship holder": 1,
        "Debtor": 0,
        "Admission grade": 155.0,
        "Previous qualification (grade)": 150.0,
        "Age at enrollment": 18,
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_def = predictor.predict_one(json.loads(json.dumps(default_payload)))
        res_high = predictor.predict_one(high_risk)
        res_low = predictor.predict_one(low_risk)

    shap_warnings = [w for w in caught if "TreeExplainer" in str(w.message)]
    assert len(shap_warnings) == 0, "UserWarning legacy SHAP seharusnya sudah diredam di ml/inference.py."

    expected_fallback = bool(predictor.audit_metadata["is_fallback_mode"])
    expected_gate = str(predictor.audit_metadata["gate_status"])

    for res in (res_def, res_high, res_low):
        serialized = json.dumps(res, allow_nan=False)
        parsed = json.loads(serialized)
        assert parsed["prediction"] in {0, 1}
        assert 0.0 <= parsed["risk_probability"] <= 1.0
        assert parsed["is_fallback_mode"] is expected_fallback
        assert parsed["requires_manual_verification"] is expected_fallback
        assert parsed["gate_status"] == expected_gate
        assert "base_value" in parsed
        assert len(parsed["shap_values"]) == 10
        assert len(parsed["top_factors"]) == 4
        # Verifikasi local accuracy (additivity) TreeSHAP: sigmoid(base_value + sum(shap)) == risk_probability
        reconstructed = float(expit(parsed["base_value"] + sum(parsed["shap_values"].values())))
        assert abs(reconstructed - parsed["risk_probability"]) < 1e-4

    assert res_high["prediction"] == 1
    assert res_high["risk_probability"] > 0.90
    assert res_low["prediction"] == 0
    assert res_low["risk_probability"] < 0.10


def test_startup_integrity_and_artifact_hash_verification(predictor: FairEduPredictor) -> None:
    """Memastikan startup integrity check & verify_artifact_hash berjalan benar."""
    assert predictor.verify_artifact_hash() is True


def test_numpy_scalars_accepted_and_caller_payload_not_mutated(
    predictor: FairEduPredictor, default_payload: dict[str, Any]
) -> None:
    """Memastikan skalar NumPy (dari pandas/SQL) diterima dan dict pemanggil tidak dimutasi."""
    np_payload = {
        k: (np.int64(v) if isinstance(v, int) else np.float64(v))
        for k, v in default_payload.items()
    }
    snapshot = copy.deepcopy(np_payload)
    res_np = predictor.predict_one(np_payload)
    res_py = predictor.predict_one(default_payload)

    assert np_payload == snapshot
    assert res_np == res_py


def test_concurrent_thread_safety_zero_warnings_and_deterministic(
    predictor: FairEduPredictor, default_payload: dict[str, Any]
) -> None:
    """Simulasi beban threadpool FastAPI (24 thread x 15 request = 360 panggilan paralel)."""
    high_risk = {
        **default_payload,
        "Curricular units 1st sem (approved)": 0,
        "Curricular units 1st sem (grade)": 0.0,
        "Tuition fees up to date": 0,
        "Debtor": 1,
    }
    ref_def = predictor.predict_one(default_payload)
    ref_high = predictor.predict_one(high_risk)

    def _call(idx: int) -> int:
        payload = default_payload if idx % 2 == 0 else high_risk
        expected = ref_def if idx % 2 == 0 else ref_high
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = predictor.predict_one(payload)
        assert out == expected
        return len(caught)

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        leaked = list(pool.map(_call, range(360)))

    assert sum(leaked) == 0, f"Ditemukan {sum(leaked)} warning bocor pada eksekusi paralel."


def test_cwd_independence_for_production_startup() -> None:
    """Memastikan FairEduPredictor tetap memuat artefak saat FastAPI dijalankan dari direktori lain."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from ml.inference import FairEduPredictor; p = FairEduPredictor(); assert p.verify_artifact_hash()",
        ],
        cwd=str(PROJECT_ROOT.parent),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Startup lintas direktori gagal: {proc.stderr}"


def test_overflow_rejected_even_when_unbounded(
    predictor: FairEduPredictor, default_payload: dict[str, Any]
) -> None:
    """Memastikan int64/float64 overflow ditolak rapi sebagai 422 meski enforce_schema_bounds=False."""
    for bad_val, expected_code in (
        (10**400, "INTEGER_OVERFLOW"),
        (1e30, "INTEGER_OVERFLOW"),
    ):
        payload = {**default_payload, "Age at enrollment": bad_val}
        with pytest.raises(PayloadValidationError) as exc_info:
            predictor.predict_one(payload, enforce_schema_bounds=False)
        assert expected_code in {e["code"] for e in exc_info.value.errors}

    payload_f = {**default_payload, "Admission grade": 10**400}
    with pytest.raises(PayloadValidationError) as exc_info:
        predictor.predict_one(payload_f, enforce_schema_bounds=False)
    assert "FLOAT_OVERFLOW" in {e["code"] for e in exc_info.value.errors}


@pytest.mark.parametrize("bad_top_k", [0, -1, 11, None, True, False, "4", 2.5])
def test_invalid_top_k_shap_raises_value_error(
    predictor: FairEduPredictor, default_payload: dict[str, Any], bad_top_k: Any
) -> None:
    """Memastikan parameter top_k_shap yang tidak valid ditolak eksplisit."""
    with pytest.raises(ValueError):
        predictor.predict_one(default_payload, top_k_shap=bad_top_k)


def test_ethics_gate_ieee754_exact_boundary_passes() -> None:
    """Memastikan 0.80 - 0.75 (0.050000000000000044 di IEEE-754) tidak gagal palsu pada Hard Gate 3."""
    res = evaluate_ethics_gate(
        {
            "eo_tpr_diff": 0.08,
            "recall_dropout": 0.70,
            "precision_dropout": 0.50,
            "caseload_pct": 0.65,
            "dp_diff": 0.10,
            "disparate_impact": 0.80,
            "eo_fpr_diff": 0.10,
            "tpr_by_group": {0: 0.70, 1: 0.75},
        },
        baseline_tpr_by_group={0: 0.75, 1: 0.80},
        is_deterministic=True,
    )
    assert res["passed_all_hard_gates"] is True
    assert res["gate_status"] == "MEMENUHI_AMBANG"


def test_shuffled_key_order_gives_identical_prediction(
    predictor: FairEduPredictor, default_payload: dict[str, Any]
) -> None:
    """Memastikan urutan kunci JSON yang teracak tetap menghasilkan prediksi & SHAP identik."""
    reversed_payload = dict(reversed(list(default_payload.items())))
    res_normal = predictor.predict_one(default_payload)
    res_reversed = predictor.predict_one(reversed_payload)

    assert res_normal["prediction"] == res_reversed["prediction"]
    assert res_normal["risk_probability"] == res_reversed["risk_probability"]
    assert res_normal["shap_values"] == res_reversed["shap_values"]


def test_replay_full_test_set_matches_audit_metrics(predictor: FairEduPredictor) -> None:
    """Memutar ulang seluruh 545 baris Test Set lewat predict_one dan mencocokkan ke audit_metrics.json."""
    seed_df = pd.read_csv(SEED_CSV_PATH)
    audit = json.loads(AUDIT_METRICS_PATH.read_text(encoding="utf-8"))
    test_df = seed_df.loc[seed_df["split_group"] == "test"].reset_index(drop=True)

    y_true = test_df["actual_label"].to_numpy(dtype=int)
    preds: list[int] = []
    for _, row in test_df.iterrows():
        payload = {}
        for item in predictor.schema:
            col = item["column_name"]
            payload[col] = int(row[col]) if item["dtype"] in {"int", "category"} else float(row[col])
        # enforce_schema_bounds=False agar kasus historis val/test dengan nilai < min Train Set tetap terevaluasi
        out = predictor.predict_one(payload, enforce_schema_bounds=False)
        preds.append(out["prediction"])

    assert len(preds) == 545
    tp = sum(int(p == 1 and y == 1) for p, y in zip(preds, y_true))
    fp = sum(int(p == 1 and y == 0) for p, y in zip(preds, y_true))
    tn = sum(int(p == 0 and y == 0) for p, y in zip(preds, y_true))
    fn = sum(int(p == 0 and y == 1) for p, y in zip(preds, y_true))

    caseload = tp + fp
    accuracy = round((tp + tn) / 545, 6)
    precision = round(tp / caseload, 6)
    recall = round(tp / (tp + fn), 6)

    assert caseload == audit["caseload_flagged"]
    assert accuracy == audit["accuracy"]
    assert precision == audit["precision_dropout"]
    assert recall == audit["recall_dropout"]


@pytest.mark.parametrize(
    ("mutator", "expected_code"),
    [
        (lambda p: ["not", "a", "dict"], "PAYLOAD_NOT_OBJECT"),
        (lambda p: {**p, "Gender": 1}, "FORBIDDEN_SENSITIVE_FIELD"),
        (lambda p: {**p, " Gender ": 1}, "FORBIDDEN_SENSITIVE_FIELD"),
        (lambda p: {**p, "gender_group": 0}, "FORBIDDEN_SENSITIVE_FIELD"),
        (lambda p: {**p, "nim": "123456"}, "FORBIDDEN_SENSITIVE_FIELD"),
        (lambda p: {**p, "kolom_typo": 1}, "UNKNOWN_FIELD"),
        (lambda p: {**p, 123: 1}, "UNKNOWN_FIELD"),
        (lambda p: {}, "MISSING_FIELD"),
        (lambda p: {k: v for k, v in p.items() if k != "Admission grade"}, "MISSING_FIELD"),
        (lambda p: {**p, "Curricular units 1st sem (grade)": None}, "NULL_VALUE"),
        (lambda p: {**p, "Debtor": None}, "NULL_VALUE"),
        (lambda p: {**p, "Tuition fees up to date": True}, "INVALID_TYPE_BOOL"),
        (lambda p: {**p, "Debtor": np.bool_(True)}, "INVALID_TYPE_BOOL"),
        (lambda p: {**p, "Admission grade": "126.4"}, "INVALID_TYPE_FLOAT"),
        (lambda p: {**p, "Admission grade": Decimal("126.4")}, "INVALID_TYPE_FLOAT"),
        (lambda p: {**p, "Admission grade": [126.4]}, "INVALID_TYPE_FLOAT"),
        (lambda p: {**p, "Age at enrollment": "20"}, "INVALID_TYPE_INT"),
        (lambda p: {**p, "Age at enrollment": 20.5}, "INVALID_TYPE_INT"),
        (lambda p: {**p, "Admission grade": float("nan")}, "NON_FINITE_VALUE"),
        (lambda p: {**p, "Admission grade": float("inf")}, "NON_FINITE_VALUE"),
        (lambda p: {**p, "Age at enrollment": -5}, "OUT_OF_RANGE"),
        (lambda p: {**p, "Curricular units 1st sem (grade)": 25.0}, "OUT_OF_RANGE"),
        (lambda p: {**p, "Debtor": 2}, "INVALID_OPTION"),
        (
            lambda p: {
                **p,
                "Curricular units 1st sem (approved)": 10,
                "Curricular units 1st sem (enrolled)": 5,
            },
            "CROSS_COLUMN_VIOLATION",
        ),
    ],
)
def test_malformed_payloads_rejected_with_structured_error(
    predictor: FairEduPredictor,
    default_payload: dict[str, Any],
    mutator: Any,
    expected_code: str,
) -> None:
    """Memastikan seluruh payload cacat ditolak dengan PayloadValidationError dan kode error tepat."""
    bad_payload = mutator(default_payload)
    with pytest.raises(PayloadValidationError) as exc_info:
        predictor.predict_one(bad_payload)

    codes = {err["code"] for err in exc_info.value.errors}
    assert expected_code in codes, f"Diharapkan kode {expected_code}, diterima {codes}"
