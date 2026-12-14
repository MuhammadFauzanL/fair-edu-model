"""Skrip eksplorasi dataset resmi UCI ID 697 dan spike teknis kompatibilitas stack."""

from __future__ import annotations

import importlib.metadata
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
import shap
from fairlearn.metrics import MetricFrame, true_positive_rate, true_positive_rate_difference
from fairlearn.reductions import GridSearch, TruePositiveRateParity
from lightgbm import LGBMClassifier
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

RANDOM_SEED = 42
LIGHTGBM_SPECIAL_CHARS = set('\t\n"[]{}:,')

# Usulan awal 10 fitur Semester 1 mencakup 4 domain PRD Bagian 2.4:
# (1) Capaian unit akademik Semester 1, (2) Status kepatuhan biaya/beasiswa,
# (3) Kualifikasi masuk/studi, (4) Demografi non-sensitif.
PROPOSED_10_FEATURES: list[str] = [
    # Capaian akademik Semester 1
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    # Status kepatuhan biaya & beasiswa
    "Tuition fees up to date",
    "Scholarship holder",
    "Debtor",
    # Kualifikasi masuk / riwayat pendaftaran
    "Admission grade",
    "Previous qualification (grade)",
    # Demografi non-sensitif
    "Age at enrollment",
]


def get_library_versions() -> dict[str, str]:
    """Mengambil versi pustaka terpasang secara akurat via importlib.metadata."""
    packages = [
        "lightgbm",
        "fairlearn",
        "shap",
        "scikit-learn",
        "ucimlrepo",
        "pandas",
        "numpy",
        "scipy",
        "joblib",
        "pytest",
    ]
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "NOT_INSTALLED"
    return versions


def fetch_and_inspect_uci() -> tuple[pd.DataFrame, pd.Series, Any]:
    """Mengunduh dataset UCI 697 resmi dan mencetak inspeksi skema mentah."""
    dataset = fetch_ucirepo(id=697)
    X: pd.DataFrame = dataset.data.features.copy()
    targets_df: pd.DataFrame = dataset.data.targets.copy()

    if targets_df.shape[1] != 1:
        raise ValueError(f"Expected 1 target column, found {targets_df.shape[1]}")
    y_raw: pd.Series = targets_df.iloc[:, 0].copy()

    print("=== [1] INSPEKSI DATASET MENTAH UCI ID 697 ===")
    print(f"Metadata name: {dataset.metadata.get('name')}")
    print(f"Metadata UCI ID: {dataset.metadata.get('uci_id')}")
    print(f"Raw X shape: {X.shape}, Raw y shape: {y_raw.shape}")
    print(f"Total missing values in X: {int(X.isna().sum().sum())}")
    print(f"Total missing values in y: {int(y_raw.isna().sum())}")
    print("\nDistribusi Target mentah:")
    for label, count in y_raw.value_counts(dropna=False).items():
        pct = count / len(y_raw) * 100
        print(f"  - {label!r}: {count} ({pct:.2f}%)")

    print("\nDaftar lengkap 36 kolom fitur UCI 697 (1-based):")
    for idx, col in enumerate(X.columns, start=1):
        s = X[col]
        print(
            f"  {idx:2d}. col={col!r} | dtype={s.dtype} | "
            f"min={s.min()} | max={s.max()} | nunique={s.nunique()}"
        )

    variables_df = getattr(dataset, "variables", None)
    if isinstance(variables_df, pd.DataFrame):
        print("\nMetadata variabel relevan (Gender, Finansial, Semester 1, Makro, Target):")
        target_vars = {
            "Gender",
            "Debtor",
            "Tuition fees up to date",
            "Scholarship holder",
            "Target",
            "Marital Status",
            "Application mode",
            "Course",
            "Previous qualification",
            "Previous qualification (grade)",
            "Nacionality",
            "Admission grade",
            "Age at enrollment",
        }
        for _, row in variables_df.iterrows():
            name = str(row.get("name", ""))
            if name in target_vars or "1st sem" in name.lower() or "2nd sem" in name.lower():
                desc = row.get("description")
                vtype = row.get("type")
                units = row.get("units")
                print(
                    f"  - {name!r} | type={vtype} | units={units} | desc={desc!r}"
                )

    return X, y_raw, dataset


def prepare_binary_dataset(
    X: pd.DataFrame, y_raw: pd.Series
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Menyaring kelas Enrolled dan memetakan target biner Dropout=1, Graduate=0."""
    mask_binary = y_raw != "Enrolled"
    X_bin = X.loc[mask_binary].copy().reset_index(drop=True)
    y_filtered = y_raw.loc[mask_binary].reset_index(drop=True)

    label_map = {"Dropout": 1, "Graduate": 0}
    unexpected = set(y_filtered.unique()) - set(label_map.keys())
    if unexpected:
        raise ValueError(f"Label target tidak terduga setelah filter Enrolled: {unexpected}")

    y_bin = y_filtered.map(label_map).astype(int)
    if y_bin.isna().any():
        raise ValueError("Ditemukan NaN pada target biner.")

    if "Gender" not in X_bin.columns:
        raise KeyError("Kolom 'Gender' tidak ditemukan pada dataset.")
    gender = X_bin["Gender"].copy()

    print("\n=== [2] DATASET BINER (TANPA ENROLLED) & DISTRIBUSI GENDER ===")
    print(f"Total baris biner: {len(X_bin)} (dibuang Enrolled: {int((~mask_binary).sum())})")
    n_drop = int((y_bin == 1).sum())
    n_grad = int((y_bin == 0).sum())
    print(f"  - Dropout (1):  {n_drop} ({n_drop / len(y_bin) * 100:.2f}%)")
    print(f"  - Graduate (0): {n_grad} ({n_grad / len(y_bin) * 100:.2f}%)")

    print("\nDistribusi Gender & Laju Dropout per Gender:")
    for g_val, grp_idx in gender.groupby(gender).groups.items():
        grp_y = y_bin.loc[grp_idx]
        cnt = len(grp_y)
        drop_cnt = int((grp_y == 1).sum())
        grad_cnt = int((grp_y == 0).sum())
        drop_rate = drop_cnt / cnt * 100
        print(
            f"  - Gender={g_val}: total={cnt} ({cnt / len(y_bin) * 100:.2f}%), "
            f"Dropout={drop_cnt} ({drop_rate:.2f}%), Graduate={grad_cnt}"
        )

    ctab = pd.crosstab(gender, y_bin, rownames=["Gender"], colnames=["Target(1=Dropout)"])
    print("\nTabel kontingensi 2x2 (Gender x Target):")
    print(ctab.to_string())
    if (ctab == 0).any().any():
        raise ValueError("Ditemukan sel kosong pada kombinasi (Gender, Target).")
    print("Validasi sel kosong (Gender, Target): AMAN (semua sel > 0).")

    print("\nDistribusi fitur finansial & laju Dropout (validasi temporal Semester 1):")
    for col in ["Tuition fees up to date", "Scholarship holder", "Debtor"]:
        if col in X_bin.columns:
            print(f"  Kolom {col!r}:")
            for val, idx in X_bin.groupby(col).groups.items():
                sub_y = y_bin.loc[idx]
                print(
                    f"    nilai={val}: n={len(sub_y)} ({len(sub_y)/len(y_bin)*100:.2f}%), "
                    f"dropout_rate={sub_y.mean()*100:.2f}%"
                )

    return X_bin, y_bin, gender


def remove_leakage_and_sensitive(
    X: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Membuang fitur makroekonomi, Semester 2, dan atribut sensitif Gender."""
    macro_names = {"unemployment rate", "inflation rate", "gdp"}
    dropped_sensitive: list[str] = []
    dropped_macro: list[str] = []
    dropped_sem2: list[str] = []
    kept_cols: list[str] = []

    for col in X.columns:
        col_norm = col.strip().lower()
        if col == "Gender":
            dropped_sensitive.append(col)
        elif col_norm in macro_names:
            dropped_macro.append(col)
        elif "2nd sem" in col_norm:
            dropped_sem2.append(col)
        else:
            kept_cols.append(col)

    X_sem1 = X[kept_cols].copy()
    assert "Gender" not in X_sem1.columns, "Gender masih ada di matriks fitur!"

    dropped_summary = {
        "sensitive": dropped_sensitive,
        "macro": dropped_macro,
        "sem2": dropped_sem2,
    }

    print("\n=== [3] PEMBERSIHAN ANTI-LEAKAGE & ISOLASI GENDER ===")
    print(f"Dibuang (Sensitif):      {dropped_sensitive}")
    print(f"Dibuang (Makroekonomi):  {dropped_macro}")
    print(f"Dibuang (Semester 2):    {dropped_sem2}")
    print(f"Sisa fitur Semester 1 valid ({len(kept_cols)} kolom):")
    for i, c in enumerate(kept_cols, start=1):
        print(f"  {i:2d}. {c!r}")

    return X_sem1, dropped_summary


def create_frozen_split(
    X: pd.DataFrame,
    y: pd.Series,
    gender: pd.Series,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Melakukan stratified split beku 70% Train / 15% Val / 15% Test pada (Target, Gender)."""
    strata = y.astype(str) + "_" + gender.astype(str)
    indices = np.arange(len(X))

    idx_train, idx_temp, strata_train, strata_temp = train_test_split(
        indices,
        strata,
        test_size=0.30,
        random_state=random_state,
        stratify=strata,
    )
    idx_val, idx_test = train_test_split(
        idx_temp,
        test_size=0.50,
        random_state=random_state,
        stratify=strata_temp,
    )

    split_data: dict[str, Any] = {
        "idx_train": idx_train,
        "idx_val": idx_val,
        "idx_test": idx_test,
        "X_train": X.iloc[idx_train].copy(),
        "y_train": y.iloc[idx_train].copy(),
        "a_train": gender.iloc[idx_train].copy(),
        "X_val": X.iloc[idx_val].copy(),
        "y_val": y.iloc[idx_val].copy(),
        "a_val": gender.iloc[idx_val].copy(),
        "X_test": X.iloc[idx_test].copy(),
        "y_test": y.iloc[idx_test].copy(),
        "a_test": gender.iloc[idx_test].copy(),
    }

    print("\n=== [4] STRATIFIED SPLIT BEKU (70 / 15 / 15, SEED=42) ===")
    for name, idx in [("Train (70%)", idx_train), ("Val   (15%)", idx_val), ("Test  (15%)", idx_test)]:
        sub_y = y.iloc[idx]
        sub_a = gender.iloc[idx]
        combo = pd.crosstab(sub_a, sub_y)
        counts_str = ", ".join(
            f"(G={g},Y={t})={combo.loc[g, t]}"
            for g in sorted(combo.index)
            for t in sorted(combo.columns)
        )
        print(
            f"  {name}: n={len(idx):4d} | dropout_rate={sub_y.mean()*100:.2f}% | {counts_str}"
        )

    return split_data


def _sanitize_col_for_lgbm(col: str) -> str:
    """Membersihkan karakter khusus JSON hanya untuk salinan pembanding semua fitur."""
    return re.sub(r'[\t\n"\[\]{}:,]', "_", col)


def benchmark_feature_sets_on_val(
    X_train_all: pd.DataFrame,
    y_train: pd.Series,
    X_val_all: pd.DataFrame,
    y_val: pd.Series,
    proposed_features: list[str],
) -> tuple[list[str], float, float, float]:
    """Membandingkan ROC-AUC Validation Set antara semua fitur Semester 1 vs usulan 10 fitur."""
    print("\n=== [5] BENCHMARK VALIDATION SET: SEMUA FITUR SEM-1 VS 10 FITUR ===")

    offending_cols = [
        col for col in X_train_all.columns if any(ch in LIGHTGBM_SPECIAL_CHARS for ch in col)
    ]
    print(f"Kolom dengan karakter khusus JSON LightGBM: {offending_cols}")

    if offending_cols:
        col_map = {c: _sanitize_col_for_lgbm(c) for c in X_train_all.columns}
        X_tr_bench = X_train_all.rename(columns=col_map)
        X_va_bench = X_val_all.rename(columns=col_map)
        rev_map = {v: k for k, v in col_map.items()}
    else:
        X_tr_bench = X_train_all
        X_va_bench = X_val_all
        rev_map = {c: c for c in X_train_all.columns}

    model_all = LGBMClassifier(random_state=RANDOM_SEED, deterministic=True, verbosity=-1)
    model_all.fit(X_tr_bench, y_train)
    prob_all_val = model_all.predict_proba(X_va_bench)[:, 1]
    auc_all = float(roc_auc_score(y_val, prob_all_val))

    gain_imp = model_all.booster_.feature_importance(importance_type="gain")
    split_imp = model_all.booster_.feature_importance(importance_type="split")
    imp_df = (
        pd.DataFrame(
            {
                "column_name": [rev_map[c] for c in X_tr_bench.columns],
                "gain": gain_imp,
                "split": split_imp,
            }
        )
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )

    print(f"Validation ROC-AUC (Seluruh {X_train_all.shape[1]} fitur Semester 1): {auc_all:.6f}")
    print("\nPeringkat Feature Importance (Gain & Split) semua fitur Semester 1:")
    for i, row in imp_df.iterrows():
        print(
            f"  {i+1:2d}. {row['column_name']!r:48s} | gain={row['gain']:9.2f} | split={int(row['split']):4d}"
        )

    missing_proposed = [c for c in proposed_features if c not in X_train_all.columns]
    if missing_proposed:
        raise KeyError(f"Kolom usulan tidak ditemukan di X_sem1: {missing_proposed}")

    offending_10 = [
        c for c in proposed_features if any(ch in LIGHTGBM_SPECIAL_CHARS for ch in c)
    ]
    if offending_10:
        raise ValueError(f"Kolom usulan 10 fitur mengandung karakter JSON LightGBM: {offending_10}")

    X_train_10 = X_train_all[proposed_features].copy()
    X_val_10 = X_val_all[proposed_features].copy()

    model_10 = LGBMClassifier(random_state=RANDOM_SEED, deterministic=True, verbosity=-1)
    model_10.fit(X_train_10, y_train)
    prob_10_val = model_10.predict_proba(X_val_10)[:, 1]
    auc_10 = float(roc_auc_score(y_val, prob_10_val))
    delta_auc = auc_10 - auc_all

    print(f"\nUsulan {len(proposed_features)} fitur Semester 1:")
    for i, col in enumerate(proposed_features, start=1):
        print(f"  {i:2d}. {col!r}")
    print(f"Validation ROC-AUC ({len(proposed_features)} fitur usulan): {auc_10:.6f}")
    print(f"Selisih ROC-AUC (10 fitur - semua fitur Sem 1): {delta_auc:+.6f}")

    return proposed_features, auc_all, auc_10, delta_auc


def run_technical_spike(
    X_train_10: pd.DataFrame,
    y_train: pd.Series,
    a_train: pd.Series,
    X_val_10: pd.DataFrame,
    y_val: pd.Series,
    a_val: pd.Series,
) -> None:
    """Menjalankan spike cepat LightGBM + Fairlearn GridSearch + shap.TreeExplainer."""
    print("\n=== [6] SPIKE TEKNIS: LIGHTGBM + GRIDSEARCH + TREE_SHAP ===")

    baseline = LGBMClassifier(random_state=RANDOM_SEED, deterministic=True, verbosity=-1)
    baseline.fit(X_train_10, y_train)
    prob_base_1 = baseline.predict_proba(X_val_10)[:, 1]
    prob_base_2 = baseline.predict_proba(X_val_10)[:, 1]
    assert np.array_equal(prob_base_1, prob_base_2), "Baseline predict_proba tidak deterministik!"
    print("Baseline LGBMClassifier fit & determinisme predict_proba: OK")

    grid = GridSearch(
        estimator=LGBMClassifier(random_state=RANDOM_SEED, deterministic=True, verbosity=-1),
        constraints=TruePositiveRateParity(),
        grid_size=20,
    )
    grid.fit(X_train_10, y_train, sensitive_features=a_train)

    n_preds = len(grid.predictors_)
    all_lgbm = all(isinstance(p, LGBMClassifier) for p in grid.predictors_)
    print(f"GridSearch predictors_ count: {n_preds}")
    print(f"Semua predictors_ bertipe LGBMClassifier native: {all_lgbm}")
    if not all_lgbm:
        raise TypeError("Ada predictor GridSearch yang bukan LGBMClassifier native!")

    # Evaluasi cepat di Validation Set untuk memilih 1 kandidat representatif
    candidates: list[tuple[int, float, float]] = []
    for idx, pred in enumerate(grid.predictors_):
        y_pred_val = pred.predict(X_val_10)
        _ = pred.predict_proba(X_val_10)  # pastikan predict_proba tersedia
        rec = float(recall_score(y_val, y_pred_val))
        mf = MetricFrame(
            metrics=true_positive_rate,
            y_true=y_val,
            y_pred=y_pred_val,
            sensitive_features=a_val,
        )
        eo_tpr_diff = float(mf.difference(method="between_groups"))
        eo_tpr_diff_fn = float(
            true_positive_rate_difference(y_val, y_pred_val, sensitive_features=a_val)
        )
        assert np.isclose(eo_tpr_diff, eo_tpr_diff_fn)
        candidates.append((idx, eo_tpr_diff, rec))

    eligible = [c for c in candidates if c[2] >= 0.70]
    if eligible:
        rep_idx, rep_eo_diff, rep_rec = min(eligible, key=lambda item: (item[1], -item[2]))
    else:
        rep_idx, rep_eo_diff, rep_rec = min(candidates, key=lambda item: (item[1], -item[2]))

    print(
        f"Predictor representatif Validation: index={rep_idx}, "
        f"eo_tpr_diff={rep_eo_diff:.4f}, recall={rep_rec:.4f}"
    )

    sample_slice = X_val_10.iloc[:20]
    for label, estimator in [("baseline", baseline), (f"grid_predictor[{rep_idx}]", grid.predictors_[rep_idx])]:
        explainer = shap.TreeExplainer(estimator)
        sv1 = explainer.shap_values(sample_slice)
        sv2 = explainer.shap_values(sample_slice)
        exp_val = explainer.expected_value

        if isinstance(sv1, list):
            shapes = [np.asarray(arr).shape for arr in sv1]
            dtypes = [str(np.asarray(arr).dtype) for arr in sv1]
            has_nan = any(bool(np.isnan(arr).any()) for arr in sv1)
            det_ok = all(np.array_equal(a, b) for a, b in zip(sv1, sv2))
            print(
                f"  TreeExplainer({label}): type=list(len={len(sv1)}), "
                f"shapes={shapes}, dtypes={dtypes}, expected_value={exp_val}, "
                f"has_nan={has_nan}, deterministic={det_ok}"
            )
        else:
            arr1 = np.asarray(sv1)
            arr2 = np.asarray(sv2)
            has_nan = bool(np.isnan(arr1).any())
            det_ok = bool(np.array_equal(arr1, arr2))
            print(
                f"  TreeExplainer({label}): type={type(sv1).__name__}, "
                f"shape={arr1.shape}, dtype={arr1.dtype}, expected_value={exp_val}, "
                f"has_nan={has_nan}, deterministic={det_ok}"
            )


def main() -> None:
    """Menjalankan seluruh rangkaian eksplorasi UCI 697 dan spike teknis Tahap 1."""
    print("=== [0] VERSI PUSTAKA LINGKUNGAN ===")
    versions = get_library_versions()
    for pkg, ver in versions.items():
        print(f"  - {pkg}: {ver}")

    X_raw, y_raw, _ = fetch_and_inspect_uci()
    X_bin, y_bin, gender = prepare_binary_dataset(X_raw, y_raw)
    X_sem1, _ = remove_leakage_and_sensitive(X_bin)
    split = create_frozen_split(X_sem1, y_bin, gender, random_state=RANDOM_SEED)

    selected_10, _, _, _ = benchmark_feature_sets_on_val(
        X_train_all=split["X_train"],
        y_train=split["y_train"],
        X_val_all=split["X_val"],
        y_val=split["y_val"],
        proposed_features=PROPOSED_10_FEATURES,
    )

    run_technical_spike(
        X_train_10=split["X_train"][selected_10],
        y_train=split["y_train"],
        a_train=split["a_train"],
        X_val_10=split["X_val"][selected_10],
        y_val=split["y_val"],
        a_val=split["a_val"],
    )
    print("\n=== TAHAP 1 SELESAI DENGAN SUKSES ===")


if __name__ == "__main__":
    main()
