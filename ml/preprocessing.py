"""Modul prapemrosesan dataset UCI ID 697, anti-leakage, dan split beku."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

from ml.config import (
    AGE_ADULT_THRESHOLD,
    DISPLACED_COLUMN,
    DROPPED_TARGET_CLASS,
    FEATURE_SCHEMA_PATH,
    FEATURE_UI_SPECS,
    MACRO_COLUMNS,
    RANDOM_SEED,
    SEED_CSV_PATH,
    SELECTED_FEATURES,
    SENSITIVE_COLUMN,
    TARGET_LABEL_MAP,
    TEST_RATIO,
    TRAIN_RATIO,
    UCI_DATASET_ID,
    VAL_RATIO,
)


@dataclass
class PreparedDataset:
    """Kontainer dataset terbagi (train/val/test), seed CSV, dan skema fitur."""

    X_train: pd.DataFrame
    y_train: pd.Series
    a_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    a_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    a_test: pd.Series
    seed_df: pd.DataFrame
    feature_schema: list[dict[str, Any]]
    uci_gender_description: str
    displaced_test: pd.Series | None = None
    age_group_test: pd.Series | None = None
    uci_displaced_description: str = ""


def verify_uci_gender_metadata(variables_df: pd.DataFrame | None) -> str:
    """Memverifikasi pemetaan kode 0 dan 1 pada Gender langsung dari metadata UCI."""
    if not isinstance(variables_df, pd.DataFrame) or "name" not in variables_df.columns:
        raise ValueError("Metadata variables dari ucimlrepo tidak tersedia atau tidak valid.")

    gender_rows = variables_df.loc[variables_df["name"] == SENSITIVE_COLUMN]
    if gender_rows.empty:
        raise ValueError(f"Variabel '{SENSITIVE_COLUMN}' tidak ditemukan di metadata UCI.")

    desc = str(gender_rows.iloc[0].get("description", "")).strip()
    desc_lower = desc.lower()

    has_female_zero = bool(re.search(r"\b0\s*[–\-:=]\s*female\b", desc_lower))
    has_male_one = bool(re.search(r"\b1\s*[–\-:=]\s*male\b", desc_lower))
    if not (has_female_zero and has_male_one):
        raise ValueError(
            f"Deskripsi Gender pada metadata UCI tidak sesuai harapan ('0=female, 1=male'): {desc!r}"
        )
    return desc


def verify_uci_displaced_metadata(variables_df: pd.DataFrame | None) -> str:
    """Memverifikasi pemetaan kode 0 dan 1 pada Displaced langsung dari metadata UCI."""
    if not isinstance(variables_df, pd.DataFrame) or "name" not in variables_df.columns:
        raise ValueError("Metadata variables dari ucimlrepo tidak tersedia atau tidak valid.")

    disp_rows = variables_df.loc[variables_df["name"] == DISPLACED_COLUMN]
    if disp_rows.empty:
        raise ValueError(f"Variabel '{DISPLACED_COLUMN}' tidak ditemukan di metadata UCI.")

    desc = str(disp_rows.iloc[0].get("description", "")).strip()
    desc_lower = desc.lower()
    has_no_zero = bool(re.search(r"\b0\s*[–\-:=]\s*no\b", desc_lower))
    has_yes_one = bool(re.search(r"\b1\s*[–\-:=]\s*yes\b", desc_lower))
    if not (has_no_zero and has_yes_one):
        raise ValueError(
            f"Deskripsi Displaced pada metadata UCI tidak sesuai harapan ('0=no, 1=yes'): {desc!r}"
        )
    return desc


def fetch_raw_uci_with_metadata() -> tuple[pd.DataFrame, pd.Series, str, str]:
    """Mengunduh dataset UCI ID 697 beserta verifikasi metadata Gender dan Displaced."""
    dataset = fetch_ucirepo(id=UCI_DATASET_ID)
    X_raw: pd.DataFrame = dataset.data.features.copy()
    targets_df: pd.DataFrame = dataset.data.targets.copy()

    if targets_df.shape[1] != 1:
        raise ValueError(f"Diharapkan 1 kolom target, ditemukan {targets_df.shape[1]}")
    y_raw: pd.Series = targets_df.iloc[:, 0].copy()

    variables_df = getattr(dataset, "variables", None)
    gender_desc = verify_uci_gender_metadata(variables_df)
    displaced_desc = verify_uci_displaced_metadata(variables_df)
    return X_raw, y_raw, gender_desc, displaced_desc


def load_raw_uci_dataset() -> tuple[pd.DataFrame, pd.Series, str]:
    """Mengunduh dataset resmi UCI ID 697 melalui ucimlrepo dan memvalidasi skema dasar."""
    X_raw, y_raw, gender_desc, _ = fetch_raw_uci_with_metadata()
    return X_raw, y_raw, gender_desc


def filter_and_select_features(
    X_raw: pd.DataFrame, y_raw: pd.Series
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Menyaring kelas Enrolled, memisahkan Gender, dan mengisolasi 10 fitur Semester 1."""
    mask_binary = y_raw != DROPPED_TARGET_CLASS
    X_bin = X_raw.loc[mask_binary].copy().reset_index(drop=True)
    y_filtered = y_raw.loc[mask_binary].reset_index(drop=True)

    unexpected_labels = set(y_filtered.unique()) - set(TARGET_LABEL_MAP.keys())
    if unexpected_labels:
        raise ValueError(f"Label target tidak terduga setelah penyaringan: {unexpected_labels}")

    y_bin = y_filtered.map(TARGET_LABEL_MAP).astype(int)
    if y_bin.isna().any():
        raise ValueError("Ditemukan nilai NaN pada target biner.")

    if SENSITIVE_COLUMN not in X_bin.columns:
        raise KeyError(f"Kolom sensitif '{SENSITIVE_COLUMN}' tidak ditemukan di dataset.")
    gender = X_bin[SENSITIVE_COLUMN].astype(int).copy()

    # Hapus atribut sensitif, fitur makroekonomi, dan seluruh fitur Semester 2
    macro_norm = {col.strip().lower() for col in MACRO_COLUMNS}
    valid_sem1_cols = [
        col
        for col in X_bin.columns
        if col != SENSITIVE_COLUMN
        and col.strip().lower() not in macro_norm
        and "2nd sem" not in col.lower()
    ]

    missing_selected = [col for col in SELECTED_FEATURES if col not in valid_sem1_cols]
    if missing_selected:
        raise KeyError(f"Fitur terpilih tidak ditemukan pada pool Semester 1 valid: {missing_selected}")

    X_selected = X_bin[SELECTED_FEATURES].copy()
    assert SENSITIVE_COLUMN not in X_selected.columns, "Gender tidak boleh masuk ke matriks X!"
    return X_selected, y_bin, gender


def build_feature_schema(X_train: pd.DataFrame) -> list[dict[str, Any]]:
    """Membangun skema 10 fitur Semester 1 murni dari Train Set untuk form Streamlit & Pydantic."""
    schema: list[dict[str, Any]] = []
    for col in SELECTED_FEATURES:
        if col == SENSITIVE_COLUMN:
            raise ValueError("Kolom sensitif Gender tidak boleh berada di feature_schema.json.")
        spec = FEATURE_UI_SPECS[col]
        dtype = spec["dtype"]
        series_train = X_train[col]

        if dtype == "int":
            min_val: int | float = int(series_train.min())
            max_val: int | float = int(series_train.max())
            default_val: int | float = int(round(float(series_train.median())))
        elif dtype == "float":
            min_val = round(float(series_train.min()), 4)
            max_val = round(float(series_train.max()), 4)
            default_val = round(float(series_train.median()), 4)
        elif dtype == "category":
            min_val = int(series_train.min())
            max_val = int(series_train.max())
            default_val = int(series_train.mode().iloc[0])
        else:
            raise ValueError(f"Tipe fitur tidak dikenal untuk {col!r}: {dtype!r}")

        schema.append(
            {
                "column_name": col,
                "label_id": spec["label_id"],
                "dtype": dtype,
                "min": min_val,
                "max": max_val,
                "default_value": default_val,
                "options": spec["options"],
                "constraint_note": spec.get("constraint_note"),
            }
        )
    return schema


def prepare_frozen_splits(
    X: pd.DataFrame,
    y: pd.Series,
    gender: pd.Series,
    uci_gender_desc: str,
    random_state: int = RANDOM_SEED,
) -> PreparedDataset:
    """Melakukan stratified split beku 70/15/15 pada strata gabungan (Target, Gender)."""
    if not np.isclose(TRAIN_RATIO + VAL_RATIO + TEST_RATIO, 1.0):
        raise ValueError("Jumlah rasio train/val/test harus tepat 1.0.")

    strata = y.astype(str) + "_" + gender.astype(str)
    indices = np.arange(len(X))

    holdout_ratio = VAL_RATIO + TEST_RATIO
    idx_train, idx_temp, _, strata_temp = train_test_split(
        indices,
        strata,
        test_size=holdout_ratio,
        random_state=random_state,
        stratify=strata,
    )

    test_share_of_holdout = TEST_RATIO / holdout_ratio
    idx_val, idx_test = train_test_split(
        idx_temp,
        test_size=test_share_of_holdout,
        random_state=random_state,
        stratify=strata_temp,
    )

    split_labels = np.empty(len(X), dtype=object)
    split_labels[idx_train] = "train"
    split_labels[idx_val] = "val"
    split_labels[idx_test] = "test"

    seed_df = X.copy()
    seed_df.insert(0, "row_index", indices.astype(int))
    seed_df["gender_group"] = gender.to_numpy(dtype=int)
    seed_df["actual_label"] = y.to_numpy(dtype=int)
    seed_df["split_group"] = split_labels
    seed_df = seed_df.sort_values("row_index").reset_index(drop=True)

    X_train = X.iloc[idx_train].copy()
    feature_schema = build_feature_schema(X_train=X_train)

    return PreparedDataset(
        X_train=X_train,
        y_train=y.iloc[idx_train].copy(),
        a_train=gender.iloc[idx_train].copy(),
        X_val=X.iloc[idx_val].copy(),
        y_val=y.iloc[idx_val].copy(),
        a_val=gender.iloc[idx_val].copy(),
        X_test=X.iloc[idx_test].copy(),
        y_test=y.iloc[idx_test].copy(),
        a_test=gender.iloc[idx_test].copy(),
        seed_df=seed_df,
        feature_schema=feature_schema,
        uci_gender_description=uci_gender_desc,
    )


def load_and_prepare_dataset() -> PreparedDataset:
    """Mengunduh UCI 697, membersihkan leakage, dan menyiapkan split beku 70/15/15."""
    X_raw, y_raw, gender_desc, displaced_desc = fetch_raw_uci_with_metadata()
    X_selected, y_bin, gender = filter_and_select_features(X_raw, y_raw)
    dataset = prepare_frozen_splits(X_selected, y_bin, gender, uci_gender_desc=gender_desc)

    mask_binary = y_raw != DROPPED_TARGET_CLASS
    displaced_bin = X_raw.loc[mask_binary, DISPLACED_COLUMN].astype(int).reset_index(drop=True)
    test_indices = dataset.X_test.index
    dataset.displaced_test = displaced_bin.iloc[test_indices].copy()
    dataset.age_group_test = (
        dataset.X_test["Age at enrollment"] >= AGE_ADULT_THRESHOLD
    ).astype(int)
    dataset.uci_displaced_description = displaced_desc
    return dataset


def save_seed_csv(seed_df: pd.DataFrame, path: Path = SEED_CSV_PATH) -> Path:
    """Menyimpan data seed split beku ke berkas CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    seed_df.to_csv(path, index=False)
    return path


def save_feature_schema(
    feature_schema: list[dict[str, Any]], path: Path = FEATURE_SCHEMA_PATH
) -> Path:
    """Menyimpan skema fitur Semester 1 ke berkas JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(feature_schema, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path
