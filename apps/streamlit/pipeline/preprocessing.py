"""Preprocessing dan feature engineering data pengiriman KAI Logistik."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

REQUIRED_COLS = [
    "no paket",
    "outlet tujuan",
    "kiriman",
    "koli",
    "berat",
    "biaya kirim",
    "Jarak",
]
NUMERIC_COLS = ["koli", "berat", "biaya kirim", "Jarak"]
CORE_FEATURES = ["berat", "Jarak", "biaya kirim", "Tarif_Efektif_per_Kg"]
IQR_COLS = ["berat", "koli", "biaya kirim"]

KIRIMAN_TYPO_MAP = {
    "peket": "paket",
    "pakett": "paket",
    "pket": "paket",
}


@dataclass
class PreprocessResult:
    """Hasil lengkap tahapan preprocessing data observasi."""

    df_raw: pd.DataFrame
    df_non_paket: pd.DataFrame
    df_paket: pd.DataFrame
    df_outliers: pd.DataFrame
    df_model: pd.DataFrame
    iqr_summary: pd.DataFrame
    stats: dict


def parse_number_series(series: pd.Series) -> pd.Series:
    """Membersihkan format angka berawalan 'Rp' atau pemisah ribuan koma."""
    cleaned = (
        series.astype(str)
        .str.replace("Rp", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def validate_columns(df: pd.DataFrame) -> list[str]:
    """Mengembalikan daftar kolom wajib yang belum tersedia pada DataFrame."""
    stripped = [c.strip() for c in df.columns]
    return [c for c in REQUIRED_COLS if c not in stripped]


def preprocess_dataframe(df_raw: pd.DataFrame) -> PreprocessResult:
    """Menjalankan pembersihan data, pemisahan non-paket, feature engineering, dan filter IQR."""
    df_clean = df_raw.copy()
    df_clean.columns = [c.strip() for c in df_clean.columns]

    missing_cols = validate_columns(df_clean)
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan di CSV: {missing_cols}")

    n_awal = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=["no paket"]).copy()
    n_after_dup = len(df_clean)

    df_clean["outlet tujuan"] = df_clean["outlet tujuan"].astype(str).str.strip()
    df_clean["kiriman_norm"] = (
        df_clean["kiriman"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace(KIRIMAN_TYPO_MAP)
    )

    is_paket = df_clean["kiriman_norm"] == "paket"
    df_non_paket = df_clean[~is_paket].drop(columns=["kiriman_norm"]).reset_index(drop=True)
    df_paket = df_clean[is_paket].drop(columns=["kiriman_norm"]).copy()
    df_paket["kiriman"] = "Paket"

    for num_col in NUMERIC_COLS:
        df_paket[num_col] = parse_number_series(df_paket[num_col])

    n_paket_awal = len(df_paket)
    df_paket = df_paket.dropna(subset=NUMERIC_COLS)
    df_paket = df_paket[
        (df_paket["koli"] > 0)
        & (df_paket["berat"] > 0)
        & (df_paket["biaya kirim"] > 0)
        & (df_paket["Jarak"] > 0)
    ].reset_index(drop=True)
    n_paket_valid = len(df_paket)

    if n_paket_valid < 5:
        raise ValueError(
            "Data valid tipe 'Paket' terlalu sedikit (< 5 baris). "
            "Pastikan kolom numerik (koli, berat, biaya kirim, Jarak) terisi angka > 0."
        )

    df_paket["Tarif_Efektif_per_Kg"] = df_paket["biaya kirim"] / df_paket["berat"]

    outlier_mask = pd.Series(False, index=df_paket.index)
    iqr_summary = []
    for col in IQR_COLS:
        q1 = df_paket[col].quantile(0.25)
        q3 = df_paket[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        col_out = (df_paket[col] < lower) | (df_paket[col] > upper)
        outlier_mask |= col_out
        iqr_summary.append(
            {
                "Atribut": col,
                "Q1": float(q1),
                "Q3": float(q3),
                "IQR": float(iqr),
                "Batas_Bawah": float(lower),
                "Batas_Atas": float(upper),
                "Outlier_Terdeteksi": int(col_out.sum()),
            }
        )

    df_outliers = df_paket[outlier_mask].reset_index(drop=True)
    df_model = df_paket[~outlier_mask].reset_index(drop=True)

    if len(df_model) < 5:
        raise ValueError(
            "Data bersih setelah filter outlier IQR terlalu sedikit (< 5 baris)."
        )

    stats = {
        "n_awal": int(n_awal),
        "n_after_dup": int(n_after_dup),
        "n_duplicates_removed": int(n_awal - n_after_dup),
        "n_non_paket": int(len(df_non_paket)),
        "n_paket_awal": int(n_paket_awal),
        "n_paket_valid": int(n_paket_valid),
        "n_paket_invalid": int(n_paket_awal - n_paket_valid),
        "n_outliers": int(len(df_outliers)),
        "n_model": int(len(df_model)),
    }

    return PreprocessResult(
        df_raw=df_raw,
        df_non_paket=df_non_paket,
        df_paket=df_paket,
        df_outliers=df_outliers,
        df_model=df_model,
        iqr_summary=pd.DataFrame(iqr_summary),
        stats=stats,
    )


def min_max_scale(df: pd.DataFrame, feature_cols: list[str] | None = None):
    """Normalisasi Min-Max [0, 1] dan mengembalikan matriks ternormalisasi beserta parameter skala."""
    cols = feature_cols or CORE_FEATURES
    X_norm = np.zeros((len(df), len(cols)), dtype=np.float64)
    params = {}
    for j, col in enumerate(cols):
        vals = df[col].to_numpy(dtype=np.float64)
        vmin, vmax = vals.min(), vals.max()
        params[col] = {"min": float(vmin), "max": float(vmax)}
        X_norm[:, j] = 0.0 if vmax == vmin else (vals - vmin) / (vmax - vmin)
    return X_norm, params
