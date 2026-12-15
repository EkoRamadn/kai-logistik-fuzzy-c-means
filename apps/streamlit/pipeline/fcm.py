"""Implementasi algoritma Fuzzy C-Means (FCM), validasi klaster, dan uji stabilitas."""

import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score


def run_fcm(
    X: np.ndarray,
    c: int = 3,
    m: float = 2.0,
    epsilon: float = 1e-5,
    max_iter: int = 100,
    seed: int = 42,
    record_history: bool = False,
) -> dict:
    """Menjalankan algoritma Fuzzy C-Means pada matriks fitur ternormalisasi."""
    if c < 2 or c >= len(X):
        raise ValueError(f"Jumlah klaster C={c} tidak valid untuk {len(X)} sampel.")
    if m <= 1.0:
        raise ValueError("Fuzzifier m harus lebih besar dari 1.0.")

    rng = np.random.default_rng(seed)
    n_samples, _ = X.shape
    U = rng.random((n_samples, c))
    U = U / U.sum(axis=1, keepdims=True)

    jm_history: list[float] = []
    u_history: list[np.ndarray] = []
    converged = False
    exponent = 2.0 / (m - 1.0)

    for iteration in range(1, max_iter + 1):
        if record_history:
            u_history.append(U.copy())

        Um = U**m
        V = (Um.T @ X) / np.maximum(Um.sum(axis=0, keepdims=True).T, 1e-12)
        dist = np.linalg.norm(X[:, np.newaxis, :] - V[np.newaxis, :, :], axis=2)
        jm = float(np.sum(Um * (dist**2)))
        jm_history.append(jm)

        if iteration > 1 and abs(jm_history[-1] - jm_history[-2]) < epsilon:
            converged = True
            break

        U_new = np.zeros_like(U)
        for i in range(n_samples):
            zero_mask = dist[i] < 1e-12
            if np.any(zero_mask):
                U_new[i, zero_mask] = 1.0 / np.sum(zero_mask)
            else:
                ratios = (dist[i, :, np.newaxis] / dist[i, np.newaxis, :]) ** exponent
                U_new[i] = 1.0 / np.sum(ratios, axis=1)
        U = U_new

    return {
        "U": U,
        "V": V,
        "jm_history": jm_history,
        "U_history": u_history,
        "iterations": len(jm_history),
        "converged": converged,
    }


def get_cluster_reorder_indices(V: np.ndarray) -> list[int]:
    """Mengembalikan indeks pengurutan klaster deterministik berdasarkan centroid 'berat'."""
    c = V.shape[0]
    order_asc = np.argsort(V[:, 0])
    if c == 3:
        return [int(order_asc[2]), int(order_asc[0]), int(order_asc[1])]
    return order_asc[::-1].tolist()


def reorder_clusters(U: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mengurutkan klaster secara deterministik berdasarkan centroid 'berat' (indeks 0).

    Untuk C=3, urutan kolom mengikuti standar notebook:
    Kolom 0 = C1 (Skala Besar), Kolom 1 = C2 (Ritel Minimum), Kolom 2 = C3 (Menengah).
    Untuk C != 3, klaster diurutkan menurun berdasarkan centroid 'berat'.
    """
    target = get_cluster_reorder_indices(V)
    return U[:, target], V[target, :]


def reorder_u_history(u_history: list[np.ndarray], target: list[int]) -> list[np.ndarray]:
    """Menerapkan urutan klaster yang sama ke seluruh riwayat matriks keanggotaan."""
    return [u_mat[:, target] for u_mat in u_history]


def evaluate_fcm_metrics(X: np.ndarray, U: np.ndarray) -> tuple[float, float, float, float]:
    """Menghitung PC, PE, Silhouette Score, dan Davies-Bouldin Index."""
    n = U.shape[0]
    pc = float(np.sum(U**2) / n)
    entropy_terms = np.where(U > 0, U * np.log(np.where(U > 0, U, 1.0)), 0.0)
    pe = float(-np.sum(entropy_terms) / n)

    hard_labels = np.argmax(U, axis=1)
    if len(np.unique(hard_labels)) < 2:
        sil, dbi = 0.0, 0.0
    else:
        sil = float(silhouette_score(X, hard_labels))
        dbi = float(davies_bouldin_score(X, hard_labels))
    return pc, pe, sil, dbi


def evaluate_k_range(
    X: np.ndarray,
    c_values: list[int] | None = None,
    m: float = 2.0,
    epsilon: float = 1e-5,
    max_iter: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Membandingkan kualitas klasterisasi untuk rentang C (default 2..5)."""
    candidates = c_values or [2, 3, 4, 5]
    rows = []
    for c_val in candidates:
        if c_val >= len(X):
            continue
        res = run_fcm(X, c=c_val, m=m, epsilon=epsilon, max_iter=max_iter, seed=seed)
        pc, pe, sil, dbi = evaluate_fcm_metrics(X, res["U"])
        rows.append(
            {
                "C": c_val,
                "Iterasi": res["iterations"],
                "Jm_Akhir": res["jm_history"][-1],
                "PC": pc,
                "PE": pe,
                "Silhouette": sil,
                "DBI": dbi,
            }
        )
    return pd.DataFrame(rows)


def evaluate_seed_stability(
    X: np.ndarray,
    c: int = 3,
    m: float = 2.0,
    epsilon: float = 1e-5,
    max_iter: int = 100,
    seeds: list[int] | None = None,
) -> pd.DataFrame:
    """Menguji stabilitas konvergensi dan metrik lintas random seed."""
    seed_list = seeds or [7, 42, 123, 2026]
    rows = []
    for sd in seed_list:
        res = run_fcm(X, c=c, m=m, epsilon=epsilon, max_iter=max_iter, seed=sd)
        pc, pe, sil, dbi = evaluate_fcm_metrics(X, res["U"])
        rows.append(
            {
                "Random_Seed": sd,
                "Iterasi": res["iterations"],
                "Jm_Akhir": res["jm_history"][-1],
                "PC": pc,
                "PE": pe,
                "Silhouette": sil,
                "DBI": dbi,
            }
        )
    return pd.DataFrame(rows)
