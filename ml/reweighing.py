"""Modul pembobotan pra-pemrosesan Kamiran & Calders mandiri (tanpa AIF360)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def compute_reweighing_weights(
    y: pd.Series | np.ndarray,
    sensitive_features: pd.Series | np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Menghitung bobot sampel w(a, y) = [P(A=a) * P(Y=y)] / P(A=a, Y=y) dengan eksponen alpha.

    Melempar ValueError apabila ditemukan sel kosong pada kombinasi (Gender, Target)
    atau apabila parameter alpha tidak bernilai positif berhingga.
    """
    alpha_val = float(alpha)
    if not math.isfinite(alpha_val) or alpha_val <= 0.0:
        raise ValueError(f"Parameter alpha Reweighing harus > 0 dan berhingga, diterima {alpha!r}.")

    y_arr = np.asarray(y)
    a_arr = np.asarray(sensitive_features)

    if y_arr.ndim != 1 or a_arr.ndim != 1:
        raise ValueError("y dan sensitive_features harus berupa vektor 1 dimensi.")
    if len(y_arr) == 0 or len(y_arr) != len(a_arr):
        raise ValueError("Panjang y dan sensitive_features harus sama dan tidak boleh kosong.")

    n_total = len(y_arr)
    unique_a = sorted({int(v) for v in np.unique(a_arr)}.union({0, 1}))
    unique_y = sorted({int(v) for v in np.unique(y_arr)}.union({0, 1}))

    weights = np.empty(n_total, dtype=np.float64)

    for a_val in unique_a:
        mask_a = a_arr == a_val
        n_a = int(np.sum(mask_a))
        for y_val in unique_y:
            mask_y = y_arr == y_val
            n_y = int(np.sum(mask_y))
            mask_ay = mask_a & mask_y
            n_ay = int(np.sum(mask_ay))

            if n_ay == 0:
                raise ValueError(
                    f"Sel kosong terdeteksi pada kombinasi (Gender={a_val}, Target={y_val}). "
                    "Pembobotan Reweighing tidak dapat dihitung."
                )

            p_a = n_a / n_total
            p_y = n_y / n_total
            p_ay = n_ay / n_total
            weight_ay = (p_a * p_y) / p_ay
            weights[mask_ay] = weight_ay

    if alpha_val != 1.0:
        weights = np.power(weights, alpha_val)
        weights = weights / float(np.mean(weights))

    if not np.all(weights > 0.0):
        raise ValueError("Terdapat bobot Reweighing yang tidak bernilai positif.")
    if not np.isclose(float(np.mean(weights)), 1.0, atol=1e-12):
        raise ValueError("Rata-rata bobot Reweighing menyimpang dari 1.0.")

    return weights
