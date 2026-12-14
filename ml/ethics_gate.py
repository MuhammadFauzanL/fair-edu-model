"""Modul seleksi kandidat bebas test leakage dan Gerbang Etika Berbasis Maqashid.

CATATAN METODOLOGIS:
Seluruh ambang batas numerik pada modul ini (MAX_EO_TPR_DIFF, MIN_RECALL,
MIN_PRECISION, MAX_CASELOAD_PCT, MAX_TPR_DROP, serta ambang peringatan)
merupakan operasionalisasi rekayasa tim atas prinsip Maqashid Syariah
(Al-'Adl, Hifz al-Mal, dan La Dharar wa la Dhirar), BUKAN ketetapan fatwa
atau nash syar'i.
"""

from __future__ import annotations

from typing import Any

from ml.config import (
    GATE_EVALUATION_MODE,
    GATE_EVALUATION_POLICY,
    GENDER_LABELS,
    MAX_CASELOAD_PCT,
    MAX_EO_TPR_DIFF,
    MAX_TPR_DROP,
    MIN_PRECISION,
    MIN_RECALL,
    WARN_DP_DIFF,
    WARN_FPR_DIFF,
    WARN_MIN_DI,
)


FLOAT_TOL: float = 1e-12


def _passes_validation_efficiency_and_anti_leveling(metrics: dict[str, Any]) -> bool:
    """Memeriksa syarat minimum Hifz al-Mal dan anti-leveling down di Validation Set."""
    return bool(
        metrics["recall_dropout"] >= MIN_RECALL - FLOAT_TOL
        and metrics["precision_dropout"] >= MIN_PRECISION - FLOAT_TOL
        and metrics["caseload_pct"] <= MAX_CASELOAD_PCT + FLOAT_TOL
        and metrics["max_tpr_drop"] <= MAX_TPR_DROP + FLOAT_TOL
    )


def _ranking_key(candidate: dict[str, Any]) -> tuple[float, float, float, str]:
    """Kunci pengurutan deterministik: eo_tpr_diff terkecil, recall tertinggi, F1 tertinggi."""
    m = candidate["val_metrics"]
    return (
        float(m["eo_tpr_diff"]),
        -float(m["recall_dropout"]),
        -float(m["f1_score"]),
        str(candidate["model_id"]),
    )


def select_candidate_on_validation(
    candidates: list[dict[str, Any]],
    baseline_val_tpr_by_group: dict[int, float],
) -> dict[str, Any]:
    """Memilih Model Kandidat Utama dan Model Cadangan murni di Validation Set.

    Apabila 0 kandidat memenuhi filter Recall + Efisiensi + Anti-Leveling Down,
    cabang penyelamat langsung menetapkan Model Baseline sebagai Model Cadangan
    dengan status fallback aktif agar tidak terjadi empty list error.
    """
    baseline_cands = [c for c in candidates if c["model_id"] == "baseline"]
    if len(baseline_cands) != 1:
        raise ValueError("Kandidat 'baseline' harus berjumlah tepat 1 pada Validation Set.")
    baseline_cand = baseline_cands[0]

    grid_cands = [c for c in candidates if str(c["model_id"]).startswith("gridsearch")]
    eligible_grid = [
        c for c in grid_cands if _passes_validation_efficiency_and_anti_leveling(c["val_metrics"])
    ]
    if eligible_grid:
        best_grid_cand = min(eligible_grid, key=_ranking_key)
    elif grid_cands:
        best_grid_cand = min(grid_cands, key=_ranking_key)
    else:
        best_grid_cand = None

    rew_cands = [c for c in candidates if c.get("scenario") == "reweighing"]
    eligible_rew = [
        c for c in rew_cands if _passes_validation_efficiency_and_anti_leveling(c["val_metrics"])
    ]
    if eligible_rew:
        best_rew_cand = min(eligible_rew, key=_ranking_key)
    elif rew_cands:
        best_rew_cand = min(rew_cands, key=_ranking_key)
    else:
        best_rew_cand = None

    eligible = [
        c for c in candidates if _passes_validation_efficiency_and_anti_leveling(c["val_metrics"])
    ]

    if not eligible:
        return {
            "has_eligible_candidate": False,
            "primary_candidate": None,
            "fallback_candidate": baseline_cand,
            "best_reweighing_candidate": best_rew_cand,
            "best_gridsearch_candidate": best_grid_cand,
            "eligible_count": 0,
            "total_candidates": len(candidates),
            "is_fallback_mode": True,
            "gate_status": "TIDAK_LOLOS_GERBANG",
            "baseline_val_tpr_by_group": baseline_val_tpr_by_group,
            "selection_reason": (
                "Cabang penyelamat Validation Set aktif: 0 kandidat memenuhi filter "
                f"recall >= {MIN_RECALL:.2f}, precision >= {MIN_PRECISION:.2f}, "
                f"caseload_pct <= {MAX_CASELOAD_PCT:.2f}, dan max_tpr_drop <= {MAX_TPR_DROP:.2f}. "
                "Model Baseline langsung ditetapkan sebagai Model Cadangan (Fallback)."
            ),
        }

    ranked = sorted(eligible, key=_ranking_key)
    primary_cand = ranked[0]
    return {
        "has_eligible_candidate": True,
        "primary_candidate": primary_cand,
        "fallback_candidate": baseline_cand,
        "best_reweighing_candidate": best_rew_cand,
        "best_gridsearch_candidate": best_grid_cand,
        "eligible_count": len(eligible),
        "total_candidates": len(candidates),
        "is_fallback_mode": False,
        "gate_status": "MENUNGGU_UJI_TEST_SET",
        "baseline_val_tpr_by_group": baseline_val_tpr_by_group,
        "selection_reason": (
            f"{len(eligible)} dari {len(candidates)} kandidat lolos saringan Validation Set. "
            f"Peringkat 1 terpilih: {primary_cand['model_id']} "
            f"(val eo_tpr_diff={primary_cand['val_metrics']['eo_tpr_diff']:.4f}, "
            f"val recall={primary_cand['val_metrics']['recall_dropout']:.4f}, "
            f"val precision={primary_cand['val_metrics']['precision_dropout']:.4f}, "
            f"val caseload_pct={primary_cand['val_metrics']['caseload_pct']:.4f})."
        ),
    }


def evaluate_ethics_gate(
    candidate_metrics: dict[str, Any],
    baseline_tpr_by_group: dict[int, float],
    is_deterministic: bool = True,
) -> dict[str, Any]:
    """Mengevaluasi estimasi titik kandidat terhadap 4 Hard Gate dan metrik peringatan.

    Ambang numerik pada gerbang ini merupakan operasionalisasi rekayasa tim atas
    prinsip Maqashid Syariah, bukan ketetapan fatwa atau nash syar'i.
    """
    eo_tpr_diff = float(candidate_metrics["eo_tpr_diff"])
    recall_dropout = float(candidate_metrics["recall_dropout"])
    precision_dropout = float(candidate_metrics["precision_dropout"])
    caseload_pct = float(candidate_metrics["caseload_pct"])
    dp_diff = float(candidate_metrics["dp_diff"])
    disparate_impact = float(candidate_metrics["disparate_impact"])
    eo_fpr_diff = float(candidate_metrics["eo_fpr_diff"])

    cand_tpr_by_group: dict[int, float] = candidate_metrics["tpr_by_group"]
    tpr_drop_by_group: dict[str, float] = {}
    max_tpr_drop = 0.0
    for g_code, base_tpr in baseline_tpr_by_group.items():
        cand_tpr = float(cand_tpr_by_group[g_code])
        drop = max(0.0, float(base_tpr) - cand_tpr)
        max_tpr_drop = max(max_tpr_drop, drop)
        g_label = GENDER_LABELS.get(g_code, f"Group_{g_code}")
        tpr_drop_by_group[g_label] = round(drop, 6)

    gate1_pass = eo_tpr_diff <= MAX_EO_TPR_DIFF + FLOAT_TOL
    gate2_recall_pass = recall_dropout >= MIN_RECALL - FLOAT_TOL
    gate2_precision_pass = precision_dropout >= MIN_PRECISION - FLOAT_TOL
    gate2_caseload_pass = caseload_pct <= MAX_CASELOAD_PCT + FLOAT_TOL
    gate2_pass = gate2_recall_pass and gate2_precision_pass and gate2_caseload_pass
    gate3_pass = max_tpr_drop <= MAX_TPR_DROP + FLOAT_TOL
    gate4_pass = bool(is_deterministic)

    failure_reasons: list[str] = []
    if not gate1_pass:
        failure_reasons.append(
            f"Hard Gate 1 gagal: eo_tpr_diff={eo_tpr_diff:.4f} > {MAX_EO_TPR_DIFF:.2f}"
        )
    if not gate2_recall_pass:
        failure_reasons.append(
            f"Hard Gate 2 (Recall) gagal: recall_dropout={recall_dropout:.4f} < {MIN_RECALL:.2f}"
        )
    if not gate2_precision_pass:
        failure_reasons.append(
            f"Hard Gate 2 (Precision) gagal: precision_dropout={precision_dropout:.4f} < {MIN_PRECISION:.2f}"
        )
    if not gate2_caseload_pass:
        failure_reasons.append(
            f"Hard Gate 2 (Caseload) gagal: caseload_pct={caseload_pct:.4f} > {MAX_CASELOAD_PCT:.2f}"
        )
    if not gate3_pass:
        failure_reasons.append(
            f"Hard Gate 3 (Anti-Leveling Down) gagal: max_tpr_drop={max_tpr_drop:.4f} > {MAX_TPR_DROP:.2f}"
        )
    if not gate4_pass:
        failure_reasons.append("Hard Gate 4 gagal: inferensi model tidak deterministik.")

    passed_all = gate1_pass and gate2_pass and gate3_pass and gate4_pass
    gate_status = "MEMENUHI_AMBANG" if passed_all else "TIDAK_LOLOS_GERBANG"
    is_fallback_mode = not passed_all

    warning_flags = {
        "warn_dp_diff": bool(dp_diff > WARN_DP_DIFF),
        "warn_disparate_impact": bool(disparate_impact < WARN_MIN_DI),
        "warn_fpr_diff": bool(eo_fpr_diff > WARN_FPR_DIFF),
    }

    return {
        "passed_all_hard_gates": passed_all,
        "gate_status": gate_status,
        "is_fallback_mode": is_fallback_mode,
        "evaluation_mode": GATE_EVALUATION_MODE,
        "evaluation_policy": GATE_EVALUATION_POLICY,
        "thresholds": {
            "max_eo_tpr_diff": MAX_EO_TPR_DIFF,
            "min_recall": MIN_RECALL,
            "min_precision": MIN_PRECISION,
            "max_caseload_pct": MAX_CASELOAD_PCT,
            "max_tpr_drop": MAX_TPR_DROP,
            "warn_dp_diff": WARN_DP_DIFF,
            "warn_min_di": WARN_MIN_DI,
            "warn_fpr_diff": WARN_FPR_DIFF,
        },
        "hard_gates": {
            "gate_1_al_adl_equal_opportunity": {
                "passed": gate1_pass,
                "eo_tpr_diff": round(eo_tpr_diff, 6),
                "threshold_max": MAX_EO_TPR_DIFF,
            },
            "gate_2_hifz_al_mal_utility_efficiency": {
                "passed": gate2_pass,
                "recall_dropout": round(recall_dropout, 6),
                "min_recall": MIN_RECALL,
                "precision_dropout": round(precision_dropout, 6),
                "min_precision": MIN_PRECISION,
                "caseload_pct": round(caseload_pct, 6),
                "max_caseload_pct": MAX_CASELOAD_PCT,
            },
            "gate_3_la_dharar_anti_leveling_down": {
                "passed": gate3_pass,
                "max_tpr_drop": round(max_tpr_drop, 6),
                "threshold_max": MAX_TPR_DROP,
                "tpr_drop_by_group": tpr_drop_by_group,
            },
            "gate_4_determinism": {
                "passed": gate4_pass,
            },
        },
        "warning_flags": warning_flags,
        "failure_reasons": failure_reasons,
    }
