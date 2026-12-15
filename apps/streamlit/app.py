"""Aplikasi Streamlit untuk Klasterisasi Fuzzy C-Means KAI Logistik."""

from pathlib import Path
import sys
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components import (  # noqa: E402
    render_convergence_history,
    render_feature_distributions,
    render_k_comparison_charts,
    render_package_explorer,
    render_pca_scatter,
    render_sidebar,
    render_zone_summary_charts,
)
from pipeline import (  # noqa: E402
    build_csv_bytes,
    build_json_bytes,
    build_pdf_bytes,
    build_results_payload,
    evaluate_k_range,
    evaluate_seed_stability,
    get_cluster_reorder_indices,
    min_max_scale,
    preprocess_dataframe,
    reorder_clusters,
    reorder_u_history,
    run_fcm,
)
from pipeline.preprocessing import REQUIRED_COLS, validate_columns  # noqa: E402

st.set_page_config(
    page_title="KAI Logistik — Fuzzy C-Means",
    page_icon="🚆",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def execute_pipeline(
    df_raw: pd.DataFrame,
    c: int,
    m: float,
    epsilon: float,
    max_iter: int,
    seed: int,
    dom_threshold: float,
    diff_threshold: float,
) -> dict:
    """Menjalankan seluruh pipeline analisis FCM secara tercache."""
    prep = preprocess_dataframe(df_raw)
    X_scaled, scaler_params = min_max_scale(prep.df_model)

    fcm_res = run_fcm(
        X_scaled,
        c=c,
        m=m,
        epsilon=epsilon,
        max_iter=max_iter,
        seed=seed,
        record_history=True,
    )
    reorder_idx = get_cluster_reorder_indices(fcm_res["V"])
    U_final, V_final = reorder_clusters(fcm_res["U"], fcm_res["V"])
    fcm_res["U_history"] = reorder_u_history(fcm_res["U_history"], reorder_idx)

    results = build_results_payload(
        df_model=prep.df_model,
        X_scaled=X_scaled,
        scaler_params=scaler_params,
        fcm_res=fcm_res,
        U_final=U_final,
        V_final=V_final,
        n_non_paket=len(prep.df_non_paket),
        n_outliers=len(prep.df_outliers),
        c=c,
        m=m,
        epsilon=epsilon,
        seed=seed,
        dom_threshold=dom_threshold,
        diff_threshold=diff_threshold,
    )
    df_eval = evaluate_k_range(X_scaled, m=m, epsilon=epsilon, max_iter=max_iter, seed=seed)
    df_stability = evaluate_seed_stability(X_scaled, c=c, m=m, epsilon=epsilon, max_iter=max_iter)

    return {
        "prep": prep,
        "fcm_res": fcm_res,
        "results": results,
        "df_eval": df_eval,
        "df_stability": df_stability,
    }


def main() -> None:
    st.title("KAI Logistik — Dashboard Klasterisasi Fuzzy C-Means")
    st.caption(
        "Pemetaan paket kiriman ke zona penataan ruang muat gerbong kereta api "
        "berdasarkan berat, jarak, biaya kirim, dan tarif efektif per kg."
    )

    cfg = render_sidebar()

    if cfg.df_raw is None:
        st.info("Pilih dataset bawaan atau unggah file CSV di sidebar untuk memulai analisis.")
        return

    missing_cols = validate_columns(cfg.df_raw)
    if missing_cols:
        st.error(
            f"File `{cfg.dataset_name}` tidak memiliki kolom wajib berikut: {', '.join(missing_cols)}. "
            f"Kolom wajib: {', '.join(REQUIRED_COLS)}."
        )
        with st.expander("Pratinjau Data Mentah"):
            st.dataframe(cfg.df_raw.head(10), width="stretch")
        return

    if cfg.run_clicked or "last_run" not in st.session_state:
        try:
            with st.spinner("Menjalankan preprocessing dan klasterisasi Fuzzy C-Means..."):
                st.session_state["last_run"] = execute_pipeline(
                    df_raw=cfg.df_raw,
                    c=cfg.c_clusters,
                    m=cfg.m_fuzzifier,
                    epsilon=cfg.epsilon,
                    max_iter=cfg.max_iter,
                    seed=cfg.seed,
                    dom_threshold=cfg.dom_threshold,
                    diff_threshold=cfg.diff_threshold,
                )
                st.session_state["last_dataset_name"] = cfg.dataset_name
        except ValueError as exc:
            st.error(f"Gagal memproses data: {exc}")
            return

    run_data = st.session_state["last_run"]
    prep = run_data["prep"]
    fcm_res = run_data["fcm_res"]
    res = run_data["results"]
    payload = res["payload"]
    metrics = payload["validation_metrics"]
    df_output = res["df_output"]

    st.success(
        f"Dataset aktif: **{st.session_state.get('last_dataset_name', cfg.dataset_name)}** | "
        f"Baris mentah: {prep.stats['n_awal']} | "
        f"Paket valid dianalisis: {prep.stats['n_model']} | "
        f"Konvergen dalam {fcm_res['iterations']} iterasi."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Ringkasan & Validasi",
            "Visualisasi PCA & EDA",
            "Daftar & Detail Paket",
            "Ekspor & Laporan",
        ]
    )

    with tab1:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Paket Dianalisis", f"{prep.stats['n_model']}")
        k2.metric("Non-Paket Dipisahkan", f"{prep.stats['n_non_paket']}")
        k3.metric("Outlier IQR Disaring", f"{prep.stats['n_outliers']}")
        k4.metric("Iterasi / Konvergen", f"{fcm_res['iterations']} / {'Ya' if fcm_res['converged'] else 'Tidak'}")

        st.subheader("Alokasi Zona Penataan Gerbong")
        render_zone_summary_charts(res["zone_summary"])
        st.dataframe(res["zone_summary"], width="stretch", hide_index=True)

        st.divider()
        st.subheader("Metrik Validasi Internal (Model Terpilih)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Partition Coefficient (PC)", f"{metrics['partition_coefficient_pc']:.4f}", help="Mendekati 1 lebih baik")
        m2.metric("Partition Entropy (PE)", f"{metrics['partition_entropy_pe']:.4f}", help="Mendekati 0 lebih baik")
        m3.metric("Silhouette Score", f"{metrics['silhouette_score']:.4f}", help="Lebih tinggi lebih baik")
        m4.metric("Davies-Bouldin Index", f"{metrics['davies_bouldin_index']:.4f}", help="Mendekati 0 lebih baik")

        st.subheader("Perbandingan Kualitas Klaster (C = 2..5)")
        render_k_comparison_charts(run_data["df_eval"])
        with st.expander("Tabel Perbandingan & Uji Stabilitas Random Seed"):
            st.markdown("**Evaluasi Rentang Jumlah Klaster (C = 2..5)**")
            st.dataframe(run_data["df_eval"], width="stretch", hide_index=True)
            st.markdown("**Uji Stabilitas Lintas Random Seed**")
            st.dataframe(run_data["df_stability"], width="stretch", hide_index=True)

        st.divider()
        st.subheader("Riwayat Konvergensi Iterasi (J_m)")
        render_convergence_history(
            jm_history=fcm_res["jm_history"],
            epsilon=payload["parameters"]["epsilon"],
            converged=fcm_res["converged"],
            u_history=fcm_res["U_history"],
            df_output=df_output,
            membership_cols=res["membership_cols"],
        )

    with tab2:
        st.subheader("Proyeksi PCA 2D & Profil Centroid")
        render_pca_scatter(
            df_output=df_output,
            V_pca=res["V_pca"],
            variance_ratio=res["pca_variance_ratio"],
            membership_cols=res["membership_cols"],
        )
        st.markdown("**Profil Pusat Klaster (Centroid) dalam Skala Asli**")
        st.dataframe(res["df_centroids"], width="stretch")

        st.divider()
        st.subheader("Distribusi Fitur Utama per Zona")
        render_feature_distributions(df_output)

        with st.expander("Ringkasan Filter Outlier IQR"):
            st.dataframe(prep.iqr_summary, width="stretch", hide_index=True)

    with tab3:
        render_package_explorer(df_output=df_output, membership_cols=res["membership_cols"])

    with tab4:
        st.subheader("Unduh Hasil Klasterisasi & Laporan")
        st.write("Pilih format ekspor yang dibutuhkan untuk operasional atau dokumentasi.")

        active_name = st.session_state.get("last_dataset_name", cfg.dataset_name)
        csv_bytes = build_csv_bytes(df_output)
        json_bytes = build_json_bytes(payload)
        pdf_bytes = build_pdf_bytes(
            df_output=df_output,
            payload=payload,
            membership_cols=res["membership_cols"],
            dataset_name=active_name,
        )

        e1, e2, e3 = st.columns(3)
        with e1:
            st.download_button(
                label="Unduh Hasil (.CSV)",
                data=csv_bytes,
                file_name="hasil_klaster_kai_logistik.csv",
                mime="text/csv",
                width="stretch",
            )
        with e2:
            st.download_button(
                label="Unduh Hasil & Metrik (.JSON)",
                data=json_bytes,
                file_name="hasil_klaster_kai_logistik.json",
                mime="application/json",
                width="stretch",
            )
        with e3:
            st.download_button(
                label="Unduh Laporan (.PDF)",
                data=pdf_bytes,
                file_name="laporan_hasil_program_kai_logistik.pdf",
                mime="application/pdf",
                width="stretch",
            )

        with st.expander("Pratinjau Payload JSON"):
            st.json(
                {
                    "parameters": payload["parameters"],
                    "validation_metrics": payload["validation_metrics"],
                    "summary_counts": payload["summary_counts"],
                    "non_paket_separated": payload["non_paket_separated"],
                    "outliers_filtered_iqr": payload["outliers_filtered_iqr"],
                    "packages_count": len(payload["packages"]),
                }
            )


if __name__ == "__main__":
    main()
