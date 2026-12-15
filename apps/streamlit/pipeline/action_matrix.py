"""Pemetaan Operational Action Matrix (zona gerbong) dan proyeksi PCA 2D."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .fcm import evaluate_fcm_metrics
from .preprocessing import CORE_FEATURES

ZONES = [
    "BOTTOM_CENTER",
    "MIDDLE_LAYER",
    "TOP_NEAR_DOOR",
    "INTERMEDIATE_GAP_FILLER",
]


def assign_operational_zone(
    u_row: np.ndarray,
    dom_threshold: float = 0.60,
    diff_threshold: float = 0.15,
) -> tuple[str, str, str, str]:
    """Memetakan vektor keanggotaan fuzzy satu paket ke zona penataan gerbong."""
    vals = [float(v) for v in u_row]
    c = len(vals)
    s_u = sorted(vals, reverse=True)
    max1, max2 = s_u[0], s_u[1]
    dom = int(np.argmax(vals))

    if (max1 - max2) < diff_threshold:
        return (
            "Transisi / Borderline",
            "INTERMEDIATE_GAP_FILLER",
            "Zona Fleksibel (Pengisi Celah)",
            f"|u_max1 - u_max2| = {max1 - max2:.2f} < {diff_threshold:.2f}",
        )
    if max1 <= dom_threshold:
        return (
            "Transisi Difus (Non-Dominan)",
            "INTERMEDIATE_GAP_FILLER",
            "Zona Fleksibel (Pengisi Celah)",
            f"u_max = {max1:.2f} <= {dom_threshold:.2f}",
        )

    if c == 3:
        u1, u2, u3 = vals
        if dom == 0:
            return (
                "Klaster 1 (Skala Besar/Partai)",
                "BOTTOM_CENTER",
                "Lantai Dasar - Tengah Gerbong",
                f"u1 = {u1:.2f} (> {dom_threshold:.2f})",
            )
        if dom == 2:
            return (
                "Klaster 3 (Pengiriman Menengah)",
                "MIDDLE_LAYER",
                "Lapisan Tengah Gerbong",
                f"u3 = {u3:.2f} (> {dom_threshold:.2f})",
            )
        return (
            "Klaster 2 (Paket Ritel Minimum)",
            "TOP_NEAR_DOOR",
            "Lapisan Atas / Dekat Pintu",
            f"u2 = {u2:.2f} (> {dom_threshold:.2f})",
        )

    # Pemetaan umum untuk C != 3 (terurut menurun berdasarkan centroid 'berat')
    u_dom = vals[dom]
    if dom == 0:
        return (
            "Klaster 1 (Terberat)",
            "BOTTOM_CENTER",
            "Lantai Dasar - Tengah Gerbong",
            f"u1 = {u_dom:.2f} (> {dom_threshold:.2f})",
        )
    if dom == c - 1:
        return (
            f"Klaster {c} (Teringan)",
            "TOP_NEAR_DOOR",
            "Lapisan Atas / Dekat Pintu",
            f"u{c} = {u_dom:.2f} (> {dom_threshold:.2f})",
        )
    return (
        f"Klaster {dom + 1} (Menengah)",
        "MIDDLE_LAYER",
        "Lapisan Tengah Gerbong",
        f"u{dom + 1} = {u_dom:.2f} (> {dom_threshold:.2f})",
    )


def get_membership_column_names(c: int) -> list[str]:
    """Mengembalikan nama kolom derajat keanggotaan sesuai jumlah klaster."""
    if c == 3:
        return ["u1_Skala_Besar", "u2_Ritel_Minimum", "u3_Menengah"]
    return [f"u{i + 1}" for i in range(c)]


def get_cluster_index_names(c: int) -> list[str]:
    """Mengembalikan nama label baris profil centroid sesuai jumlah klaster."""
    if c == 3:
        return [
            "Klaster 1 (Skala Besar/Partai)",
            "Klaster 2 (Ritel Minimum)",
            "Klaster 3 (Menengah)",
        ]
    return [f"Klaster {i + 1}" for i in range(c)]


def build_results_payload(
    df_model: pd.DataFrame,
    X_scaled: np.ndarray,
    scaler_params: dict,
    fcm_res: dict,
    U_final: np.ndarray,
    V_final: np.ndarray,
    n_non_paket: int,
    n_outliers: int,
    c: int = 3,
    m: float = 2.0,
    epsilon: float = 1e-5,
    seed: int = 42,
    dom_threshold: float = 0.60,
    diff_threshold: float = 0.15,
) -> dict:
    """Menyusun DataFrame hasil, profil centroid, proyeksi PCA 2D, dan payload JSON."""
    centroid_orig = {}
    for idx, col in enumerate(CORE_FEATURES):
        vmin, vmax = scaler_params[col]["min"], scaler_params[col]["max"]
        centroid_orig[col] = V_final[:, idx] * (vmax - vmin) + vmin

    df_centroids = pd.DataFrame(centroid_orig, index=get_cluster_index_names(c))

    pca = PCA(n_components=2, random_state=seed)
    X_pca = pca.fit_transform(X_scaled)
    V_pca = pca.transform(V_final)

    df_output = df_model.copy()
    mem_cols = get_membership_column_names(c)
    for idx, col_name in enumerate(mem_cols):
        df_output[col_name] = np.round(U_final[:, idx], 4)

    df_output["PC1"] = np.round(X_pca[:, 0], 4)
    df_output["PC2"] = np.round(X_pca[:, 1], 4)

    assignments = [
        assign_operational_zone(
            row,
            dom_threshold=dom_threshold,
            diff_threshold=diff_threshold,
        )
        for row in U_final
    ]
    df_output["Label_Klaster"] = [a[0] for a in assignments]
    df_output["Kode_Zona_Gerbong"] = [a[1] for a in assignments]
    df_output["Rekomendasi_Penataan"] = [a[2] for a in assignments]
    df_output["Alasan_Operasional"] = [a[3] for a in assignments]

    zone_summary = (
        df_output.groupby("Kode_Zona_Gerbong")
        .agg(
            Jumlah_Paket=("no paket", "count"),
            Total_Berat_Kg=("berat", "sum"),
            Rata_Berat_Kg=("berat", "mean"),
            Total_Biaya_Rp=("biaya kirim", "sum"),
        )
        .reset_index()
    )

    pc_f, pe_f, sil_f, dbi_f = evaluate_fcm_metrics(X_scaled, U_final)
    payload = {
        "parameters": {
            "C": int(c),
            "m": float(m),
            "epsilon": float(epsilon),
            "iterations": int(fcm_res["iterations"]),
            "converged": bool(fcm_res["converged"]),
        },
        "validation_metrics": {
            "partition_coefficient_pc": round(pc_f, 6),
            "partition_entropy_pe": round(pe_f, 6),
            "silhouette_score": round(sil_f, 6),
            "davies_bouldin_index": round(dbi_f, 6),
        },
        "summary_counts": df_output["Kode_Zona_Gerbong"].value_counts().to_dict(),
        "non_paket_separated": int(n_non_paket),
        "outliers_filtered_iqr": int(n_outliers),
        "packages": df_output.to_dict(orient="records"),
    }

    return {
        "df_output": df_output,
        "df_centroids": df_centroids,
        "zone_summary": zone_summary,
        "X_pca": X_pca,
        "V_pca": V_pca,
        "pca_variance_ratio": pca.explained_variance_ratio_,
        "membership_cols": mem_cols,
        "payload": payload,
    }
