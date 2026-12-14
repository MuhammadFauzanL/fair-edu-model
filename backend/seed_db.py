"""Skrip seeding idempoten data historis UCI 697 ke SQLite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import delete, func
from sqlmodel import Session, select

from backend.database import engine, init_db
from backend.models import HistoricalStudent
from ml.config import (
    FEATURE_UI_SPECS,
    GENDER_LABELS,
    SEED_CSV_PATH,
    SELECTED_FEATURES,
)

EXPECTED_SEED_ROWS: int = 3630


def _serialize_row_features(row: dict[str, Any]) -> str:
    """Mengonversi 10 fitur Semester 1 menjadi JSON dengan tipe int/float terstandar."""
    payload: dict[str, int | float] = {}
    for col in SELECTED_FEATURES:
        dtype = FEATURE_UI_SPECS[col]["dtype"]
        val = row[col]
        payload[col] = int(val) if dtype in {"int", "category"} else float(val)
    return json.dumps(payload, ensure_ascii=False)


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


def get_historical_seed_stats(session: Session) -> dict[str, Any]:
    """Menghitung statistik agregat data historis langsung dari database SQLite."""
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
    """Menjalankan inisialisasi tabel dan seeding data historis via CLI."""
    init_db(engine)
    with Session(engine) as session:
        inserted = seed_historical_students(session)
        stats = get_historical_seed_stats(session)
    print(f"Seed selesai: {inserted} baris baru ditambahkan.")
    print(f"Total historis tersimpan: {stats['total_rows']} baris ({stats['split_counts']}).")


if __name__ == "__main__":
    main()
