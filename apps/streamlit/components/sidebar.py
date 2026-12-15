"""Komponen sidebar untuk pemilihan sumber data dan parameter FCM."""

from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BUILTIN_DATASETS = {
    "Data Observasi Utama (data-observasi-manipulasi.csv)": PROJECT_ROOT / "data" / "data-observasi-manipulasi.csv",
    "Data Dummy (dummy_observasi_kai_logistik.csv)": PROJECT_ROOT / "data" / "dummy_observasi_kai_logistik.csv",
}


@dataclass
class SidebarConfig:
    """Konfigurasi input data dan hyperparameter dari sidebar."""

    df_raw: pd.DataFrame | None
    dataset_name: str
    c_clusters: int
    m_fuzzifier: float
    epsilon: float
    max_iter: int
    seed: int
    dom_threshold: float
    diff_threshold: float
    run_clicked: bool


def render_sidebar() -> SidebarConfig:
    """Merender kontrol sidebar dan mengembalikan konfigurasi terpilih."""
    with st.sidebar:
        st.header("Konfigurasi Analisis")

        source_mode = st.radio(
            "Sumber Dataset",
            options=["Dataset Bawaan", "Upload File CSV"],
            index=0,
        )

        df_raw = None
        dataset_name = "-"

        if source_mode == "Dataset Bawaan":
            available = {k: v for k, v in BUILTIN_DATASETS.items() if v.is_file()}
            if not available:
                st.error("Dataset bawaan tidak ditemukan pada folder data/.")
            else:
                selected_label = st.selectbox("Pilih Dataset", options=list(available.keys()))
                selected_path = available[selected_label]
                dataset_name = selected_path.name
                df_raw = pd.read_csv(selected_path)
        else:
            uploaded = st.file_uploader("Upload CSV Observasi", type=["csv"])
            if uploaded is not None:
                dataset_name = uploaded.name
                df_raw = pd.read_csv(uploaded)
            else:
                st.info("Unggah file CSV dengan 7 kolom wajib untuk memulai.")

        st.divider()
        st.subheader("Parameter Fuzzy C-Means")

        c_clusters = st.slider("Jumlah Klaster (C)", min_value=2, max_value=5, value=3, step=1)
        m_fuzzifier = st.slider("Fuzzifier (m)", min_value=1.5, max_value=3.0, value=2.0, step=0.1)
        dom_threshold = st.slider(
            "Ambang Keanggotaan Dominan",
            min_value=0.50,
            max_value=0.80,
            value=0.60,
            step=0.05,
            help="Paket dengan derajat keanggotaan tertinggi <= ambang ini masuk zona gap filler.",
        )

        with st.expander("Pengaturan Lanjutan"):
            epsilon = st.number_input(
                "Toleransi Konvergensi (epsilon)",
                min_value=1e-7,
                max_value=1e-2,
                value=1e-5,
                format="%.6f",
            )
            max_iter = st.number_input("Maksimum Iterasi", min_value=10, max_value=500, value=100, step=10)
            seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)
            diff_threshold = st.slider(
                "Ambang Selisih Borderline",
                min_value=0.05,
                max_value=0.30,
                value=0.15,
                step=0.01,
            )

        run_clicked = st.button("Jalankan Analisis", type="primary", width="stretch")

    return SidebarConfig(
        df_raw=df_raw,
        dataset_name=dataset_name,
        c_clusters=int(c_clusters),
        m_fuzzifier=float(m_fuzzifier),
        epsilon=float(epsilon),
        max_iter=int(max_iter),
        seed=int(seed),
        dom_threshold=float(dom_threshold),
        diff_threshold=float(diff_threshold),
        run_clicked=run_clicked,
    )
