"""Skrip seeding idempoten data historis UCI 697, master data, akun demo 3 role, dan kasus contoh."""

from __future__ import annotations

import base64
import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import delete, func
from sqlmodel import Session, select

from backend.config import BASE_DIR
from backend.database import engine, init_db
from backend.models import (
    AcademicPeriod,
    AcademicUnit,
    Assessment,
    HistoricalStudent,
    SiteSetting,
    User,
)
from backend.security import hash_password
from ml.config import (
    FEATURE_UI_SPECS,
    GENDER_LABELS,
    SEED_CSV_PATH,
    SELECTED_FEATURES,
)
from ml.inference import FairEduPredictor

EXPECTED_SEED_ROWS: int = 3630
DEFAULT_LOGO_SVG_PATH: Path = BASE_DIR / "frontend" / "assets" / "logo.svg"


def _serialize_row_features(row: dict[str, Any]) -> str:
    """Mengonversi 10 fitur Semester 1 menjadi JSON dengan tipe int/float terstandar."""
    payload: dict[str, int | float] = {}
    for col in SELECTED_FEATURES:
        dtype = FEATURE_UI_SPECS[col]["dtype"]
        val = row[col]
        payload[col] = int(val) if dtype in {"int", "category"} else float(val)
    return json.dumps(payload, ensure_ascii=False)


def _load_default_logo_data_uri() -> str | None:
    """Membaca logo SVG bawaan proyek menjadi Data URI Base64 untuk initial site_settings."""
    if DEFAULT_LOGO_SVG_PATH.exists():
        encoded = base64.b64encode(DEFAULT_LOGO_SVG_PATH.read_bytes()).decode("ascii")
        return f"data:image/svg+xml;base64,{encoded}"
    return None


def seed_historical_students(
    session: Session,
    csv_path: Path = SEED_CSV_PATH,
) -> int:
    """Mengisi tabel historical_students secara idempoten dari historical_students_seed.csv."""
    existing_count = int(
        session.exec(select(func.count()).select_from(HistoricalStudent)).one()
    )
    if existing_count >= EXPECTED_SEED_ROWS:
        return 0

    if 0 < existing_count < EXPECTED_SEED_ROWS:
        session.exec(delete(HistoricalStudent))
        session.commit()

    df = pd.read_csv(csv_path)
    records: list[HistoricalStudent] = []
    for row in df.to_dict(orient="records"):
        records.append(
            HistoricalStudent(
                row_index=int(row["row_index"]),
                features_json=_serialize_row_features(row),
                gender_group=int(row["gender_group"]),
                actual_label=int(row["actual_label"]),
                split_group=str(row["split_group"]),
            )
        )

    session.add_all(records)
    session.commit()
    return len(records)


def seed_core_data(
    session: Session,
    predictor: FairEduPredictor | None = None,
) -> dict[str, int]:
    """Mengisi unit akademik, periode aktif, site_settings, 4 akun demo, dan 2 kasus terpisah."""
    counts = {"units": 0, "periods": 0, "users": 0, "assessments": 0, "settings": 0}

    # 1. Academic Units
    unit_defs = [
        ("IF", "Teknik Informatika", "Fakultas Ilmu Komputer"),
        ("SI", "Sistem Informasi", "Fakultas Ilmu Komputer"),
        ("TE", "Teknik Elektro", "Fakultas Teknik"),
        ("TS", "Teknik Sipil", "Fakultas Teknik"),
        ("TIN", "Teknik Industri", "Fakultas Teknik"),
        ("MN", "Manajemen", "Fakultas Ekonomi dan Bisnis"),
        ("AK", "Akuntansi", "Fakultas Ekonomi dan Bisnis"),
        ("ES", "Ekonomi Syariah", "Fakultas Agama Islam"),
        ("PAI", "Pendidikan Agama Islam", "Fakultas Agama Islam"),
        ("HK", "Ilmu Hukum", "Fakultas Hukum"),
        ("PSI", "Psikologi", "Fakultas Psikologi"),
        ("KOM", "Ilmu Komunikasi", "Fakultas Ilmu Sosial dan Ilmu Politik"),
    ]
    unit_by_code: dict[str, AcademicUnit] = {}
    for code, name, faculty in unit_defs:
        unit = session.exec(select(AcademicUnit).where(AcademicUnit.code == code)).first()
        if unit is None:
            unit = AcademicUnit(code=code, name=name, faculty=faculty, is_active=True)
            session.add(unit)
            session.flush()
            counts["units"] += 1
        unit_by_code[code] = unit

    # 2. Active Academic Period
    active_period = session.exec(
        select(AcademicPeriod).where(AcademicPeriod.code == "2026-1")
    ).first()
    if active_period is None:
        active_period = AcademicPeriod(
            code="2026-1",
            name="Ganjil 2026/2027",
            start_date=date(2026, 9, 1),
            end_date=date(2027, 1, 31),
            is_active=True,
        )
        session.add(active_period)
        session.flush()
        counts["periods"] += 1

    # 3. Demo Users (3 Role baku)
    demo_users = [
        ("sysadmin", "Administrator Sistem", "SysAdmin123!", "system_admin", None),
        ("kaprodi_if", "Dr. Rina Kusuma (Kaprodi IF)", "Kaprodi123!", "manager_admin", unit_by_code["IF"].id),
        ("dosen_andi", "Andi Pratama, M.Kom.", "Dosen123!", "staff", unit_by_code["IF"].id),
        ("dosen_budi", "Budi Santoso, M.Kom.", "Dosen123!", "staff", unit_by_code["SI"].id),
    ]
    user_by_username: dict[str, User] = {}
    for username, full_name, raw_pwd, role, unit_id in demo_users:
        user = session.exec(select(User).where(User.username == username)).first()
        if user is None:
            user = User(
                username=username,
                full_name=full_name,
                password_hash=hash_password(raw_pwd),
                role=role,
                unit_id=unit_id,
                is_active=True,
                must_change_password=False,
            )
            session.add(user)
            session.flush()
            counts["users"] += 1
        user_by_username[username] = user

    # 4. Singleton Site Settings
    site = session.get(SiteSetting, 1)
    if site is None:
        site = SiteSetting(
            id=1,
            app_name="FairEdu Auditor",
            institution_name="Portal Pendampingan Akademik",
            login_tagline=(
                "Platform pemantauan mahasiswa Semester 1 untuk membantu dosen wali "
                "mengenali kendala akademik dan mengatur jadwal pendampingan."
            ),
            primary_color="#15803D",
            logo_data_uri=_load_default_logo_data_uri(),
            updated_by_user_id=user_by_username["sysadmin"].id,
        )
        session.add(site)
        counts["settings"] += 1

    # 5. Dua contoh kasus terpisah antar dosen wali (membuktikan row-level isolation)
    if predictor is not None:
        sample_cases = [
            (
                "DEMO-IF-001",
                user_by_username["dosen_andi"],
                unit_by_code["IF"],
                {
                    "Curricular units 1st sem (approved)": 1,
                    "Curricular units 1st sem (grade)": 9.5,
                    "Curricular units 1st sem (enrolled)": 6,
                    "Curricular units 1st sem (evaluations)": 4,
                    "Tuition fees up to date": 0,
                    "Scholarship holder": 0,
                    "Debtor": 1,
                    "Admission grade": 115.0,
                    "Previous qualification (grade)": 118.0,
                    "Age at enrollment": 24,
                },
            ),
            (
                "DEMO-SI-001",
                user_by_username["dosen_budi"],
                unit_by_code["SI"],
                {
                    "Curricular units 1st sem (approved)": 6,
                    "Curricular units 1st sem (grade)": 14.5,
                    "Curricular units 1st sem (enrolled)": 6,
                    "Curricular units 1st sem (evaluations)": 7,
                    "Tuition fees up to date": 1,
                    "Scholarship holder": 1,
                    "Debtor": 0,
                    "Admission grade": 145.0,
                    "Previous qualification (grade)": 142.0,
                    "Age at enrollment": 19,
                },
            ),
        ]
        for case_code, owner, unit, features in sample_cases:
            existing_case = session.exec(
                select(Assessment).where(Assessment.case_code == case_code)
            ).first()
            if existing_case is not None:
                continue
            pred = predictor.predict_one(features, top_k_shap=4, enforce_schema_bounds=True)
            is_fallback = bool(pred["is_fallback_mode"])
            auto_rec = None
            if (not is_fallback) and pred["gate_status"] == "MEMENUHI_AMBANG":
                auto_rec = "PRIORITAS_PENDAMPINGAN" if pred["prediction"] == 1 else "PEMANTAUAN_RUTIN"
            assert owner.id is not None
            assert unit.id is not None
            assert active_period.id is not None
            session.add(
                Assessment(
                    case_code=case_code,
                    unit_id=unit.id,
                    period_id=active_period.id,
                    created_by_user_id=owner.id,
                    assigned_to_user_id=owner.id,
                    updated_by_user_id=owner.id,
                    input_features_json=json.dumps(features, ensure_ascii=False),
                    baseline_risk_probability=float(pred["risk_probability"]),
                    prediction=int(pred["prediction"]),
                    risk_label=str(pred["risk_label"]),
                    risk_probability=float(pred["risk_probability"]),
                    decision_threshold=float(pred["decision_threshold"]),
                    base_value=float(pred["base_value"]),
                    shap_values_json=json.dumps(pred["shap_values"], ensure_ascii=False),
                    top_factors_json=json.dumps(pred["top_factors"], ensure_ascii=False),
                    active_model_name=str(pred["active_model_name"]),
                    gate_status=str(pred["gate_status"]),
                    is_fallback_mode=is_fallback,
                    requires_manual_verification=bool(pred["requires_manual_verification"]),
                    automatic_recommendation=auto_rec,
                    artifact_hash=str(pred["artifact_hash"]),
                )
            )
            counts["assessments"] += 1

    session.commit()
    return counts


def seed_all(
    session: Session,
    predictor: FairEduPredictor | None = None,
) -> dict[str, Any]:
    """Menjalankan seeding idempoten data historis UCI 697 beserta seluruh data inti v2.0."""
    hist_inserted = seed_historical_students(session)
    core_counts = seed_core_data(session, predictor=predictor)
    return {"historical_inserted": hist_inserted, "core_inserted": core_counts}


def get_historical_seed_stats(session: Session) -> dict[str, Any]:
    """Menghitung statistik agregat data historis langsung dari database."""
    total_rows = int(
        session.exec(select(func.count()).select_from(HistoricalStudent)).one()
    )

    split_rows = session.exec(
        select(HistoricalStudent.split_group, func.count()).group_by(
            HistoricalStudent.split_group
        )
    ).all()
    split_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    for split_name, cnt in split_rows:
        split_counts[str(split_name)] = int(cnt)

    gender_rows = session.exec(
        select(
            HistoricalStudent.gender_group,
            func.count(),
            func.sum(HistoricalStudent.actual_label),
        ).group_by(HistoricalStudent.gender_group)
    ).all()

    by_gender: dict[str, dict[str, Any]] = {}
    for code, cnt, dropout_sum in gender_rows:
        gender_code = int(code)
        label = GENDER_LABELS.get(gender_code, f"Group {gender_code}")
        total_g = int(cnt)
        dropouts = int(dropout_sum or 0)
        by_gender[label] = {
            "gender_code": gender_code,
            "count": total_g,
            "dropout_count": dropouts,
            "graduate_count": total_g - dropouts,
            "dropout_rate": round(dropouts / total_g, 6) if total_g else 0.0,
        }

    return {
        "total_rows": total_rows,
        "split_counts": split_counts,
        "by_gender": by_gender,
    }


def main() -> None:
    """Menjalankan inisialisasi tabel, trigger append-only, dan seeding lengkap via CLI."""
    init_db(engine)
    predictor = FairEduPredictor()
    with Session(engine) as session:
        result = seed_all(session, predictor=predictor)
        stats = get_historical_seed_stats(session)
    print(f"Seed historis ditambahkan: {result['historical_inserted']} baris.")
    print(f"Seed inti v2.0 ditambahkan: {result['core_inserted']}.")
    print(f"Total historis tersimpan: {stats['total_rows']} baris ({stats['split_counts']}).")


if __name__ == "__main__":
    main()
