"""Pengujian simulasi payload JSON (body FastAPI) & error handling pada ml/inference.py."""

from __future__ import annotations

import json
import warnings
from typing import Any

import pandas as pd
import pytest

from ml.config import AUDIT_METRICS_PATH, FEATURE_SCHEMA_PATH, SEED_CSV_PATH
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

    for res in (res_def, res_high, res_low):
        serialized = json.dumps(res, allow_nan=False)
        parsed = json.loads(serialized)
        assert parsed["prediction"] in {0, 1}
        assert 0.0 <= parsed["risk_probability"] <= 1.0
        assert parsed["is_fallback_mode"] is True
        assert parsed["requires_manual_verification"] is True
        assert parsed["gate_status"] == "TIDAK_LOLOS_GERBANG"
        assert len(parsed["shap_values"]) == 10
        assert len(parsed["top_factors"]) == 4

    assert res_high["prediction"] == 1
    assert res_high["risk_probability"] > 0.90
    assert res_low["prediction"] == 0
    assert res_low["risk_probability"] < 0.10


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
        (lambda p: {**p, "nim": "123456"}, "FORBIDDEN_SENSITIVE_FIELD"),
        (lambda p: {**p, "kolom_typo": 1}, "UNKNOWN_FIELD"),
        (lambda p: {k: v for k, v in p.items() if k != "Admission grade"}, "MISSING_FIELD"),
        (lambda p: {**p, "Curricular units 1st sem (grade)": None}, "NULL_VALUE"),
        (lambda p: {**p, "Debtor": None}, "NULL_VALUE"),
        (lambda p: {**p, "Tuition fees up to date": True}, "INVALID_TYPE_BOOL"),
        (lambda p: {**p, "Admission grade": "126.4"}, "INVALID_TYPE_FLOAT"),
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
