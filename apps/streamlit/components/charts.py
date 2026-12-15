"""Komponen visualisasi interaktif berbasis Plotly untuk Streamlit."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from pipeline.preprocessing import CORE_FEATURES

ZONE_COLOR_MAP = {
    "BOTTOM_CENTER": "#17324D",
    "MIDDLE_LAYER": "#2563EB",
    "TOP_NEAR_DOOR": "#059669",
    "INTERMEDIATE_GAP_FILLER": "#D97706",
}


def render_zone_summary_charts(zone_summary: pd.DataFrame) -> None:
    """Menampilkan grafik jumlah paket dan total beban (kg) per zona gerbong."""
    col1, col2 = st.columns(2)

    with col1:
        fig_count = px.bar(
            zone_summary,
            x="Kode_Zona_Gerbong",
            y="Jumlah_Paket",
            color="Kode_Zona_Gerbong",
            color_discrete_map=ZONE_COLOR_MAP,
            text="Jumlah_Paket",
            title="Jumlah Paket per Zona Gerbong",
        )
        fig_count.update_layout(showlegend=False, xaxis_title="", yaxis_title="Jumlah Paket")
        fig_count.update_traces(textposition="outside")
        st.plotly_chart(fig_count, width="stretch")

    with col2:
        fig_weight = px.bar(
            zone_summary,
            x="Kode_Zona_Gerbong",
            y="Total_Berat_Kg",
            color="Kode_Zona_Gerbong",
            color_discrete_map=ZONE_COLOR_MAP,
            text_auto=".1f",
            title="Total Beban (Kg) per Zona Gerbong",
        )
        fig_weight.update_layout(showlegend=False, xaxis_title="", yaxis_title="Total Berat (Kg)")
        fig_weight.update_traces(textposition="outside")
        st.plotly_chart(fig_weight, width="stretch")


def render_k_comparison_charts(df_eval: pd.DataFrame) -> None:
    """Menampilkan grafik perbandingan metrik validasi untuk C = 2..5."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Validitas Fuzzy: PC (↑) vs PE (↓)", "Separasi Klaster: Silhouette (↑) vs DBI (↓)"),
        specs=[[{"secondary_y": True}, {"secondary_y": True}]],
    )

    fig.add_trace(
        go.Scatter(x=df_eval["C"], y=df_eval["PC"], mode="lines+markers", name="PC (↑ Baik)", line=dict(color="#2563EB", width=2.5)),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df_eval["C"], y=df_eval["PE"], mode="lines+markers", name="PE (↓ Baik)", line=dict(color="#DC2626", width=2.5, dash="dash")),
        row=1,
        col=1,
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(x=df_eval["C"], y=df_eval["Silhouette"], mode="lines+markers", name="Silhouette (↑ Baik)", line=dict(color="#059669", width=2.5)),
        row=1,
        col=2,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df_eval["C"], y=df_eval["DBI"], mode="lines+markers", name="DBI (↓ Baik)", line=dict(color="#D97706", width=2.5, dash="dash")),
        row=1,
        col=2,
        secondary_y=True,
    )

    fig.update_xaxes(dtick=1, title_text="Jumlah Klaster (C)")
    fig.update_layout(height=380, legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")


def render_pca_scatter(
    df_output: pd.DataFrame,
    V_pca: np.ndarray,
    variance_ratio: np.ndarray,
    membership_cols: list[str],
) -> None:
    """Menampilkan scatter plot PCA 2D interaktif dengan titik centroid."""
    hover_cols = ["no paket", "outlet tujuan", "berat", "Jarak", "biaya kirim", *membership_cols]
    fig = px.scatter(
        df_output,
        x="PC1",
        y="PC2",
        color="Kode_Zona_Gerbong",
        color_discrete_map=ZONE_COLOR_MAP,
        symbol="Kode_Zona_Gerbong",
        hover_data=hover_cols,
        title="Proyeksi PCA 2D & Pembagian Zona Penataan Gerbong",
        labels={
            "PC1": f"PC1 ({variance_ratio[0] * 100:.1f}% variansi)",
            "PC2": f"PC2 ({variance_ratio[1] * 100:.1f}% variansi)",
        },
    )
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white")))

    for idx in range(len(V_pca)):
        fig.add_trace(
            go.Scatter(
                x=[V_pca[idx, 0]],
                y=[V_pca[idx, 1]],
                mode="markers+text",
                marker=dict(symbol="star", size=16, color="#111827", line=dict(width=1, color="white")),
                text=[f"C{idx + 1}"],
                textposition="top center",
                name=f"Centroid C{idx + 1}",
            )
        )

    fig.update_layout(height=470)
    st.plotly_chart(fig, width="stretch")


def render_feature_distributions(df_output: pd.DataFrame) -> None:
    """Menampilkan distribusi 4 fitur utama berdasarkan zona gerbong."""
    selected_feature = st.selectbox("Pilih Fitur untuk Dilihat Distribusinya", options=CORE_FEATURES, index=0)
    col1, col2 = st.columns(2)

    with col1:
        fig_hist = px.histogram(
            df_output,
            x=selected_feature,
            color="Kode_Zona_Gerbong",
            color_discrete_map=ZONE_COLOR_MAP,
            nbins=20,
            title=f"Histogram {selected_feature}",
        )
        st.plotly_chart(fig_hist, width="stretch")

    with col2:
        fig_box = px.box(
            df_output,
            x="Kode_Zona_Gerbong",
            y=selected_feature,
            color="Kode_Zona_Gerbong",
            color_discrete_map=ZONE_COLOR_MAP,
            points="all",
            title=f"Boxplot {selected_feature} per Zona",
        )
        fig_box.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig_box, width="stretch")


def render_convergence_history(
    jm_history: list[float],
    epsilon: float,
    converged: bool,
    u_history: list[np.ndarray] | None = None,
    df_output: pd.DataFrame | None = None,
    membership_cols: list[str] | None = None,
) -> None:
    """Menampilkan grafik dan tabel nilai fungsi objektif J_m per iterasi hingga konvergensi."""
    if not jm_history:
        st.info("Riwayat iterasi tidak tersedia.")
        return

    rows = []
    for idx, jm_val in enumerate(jm_history, start=1):
        delta = None if idx == 1 else abs(jm_val - jm_history[idx - 2])
        if idx == len(jm_history):
            status = f"Konvergen (< {epsilon:g})" if converged else "Batas max_iter"
        else:
            status = "Proses"
        rows.append(
            {
                "Iterasi": idx,
                "J_m": float(jm_val),
                "Delta_Jm": delta,
                "Status": status,
            }
        )

    df_iter = pd.DataFrame(rows)

    col_chart, col_tbl = st.columns([1.3, 1.0])
    with col_chart:
        fig_jm = px.line(
            df_iter,
            x="Iterasi",
            y="J_m",
            markers=True,
            hover_data={"Iterasi": True, "J_m": ":.6f", "Delta_Jm": ":.6f", "Status": True},
            title="Kurva Konvergensi Fungsi Objektif (J_m)",
        )
        fig_jm.update_traces(line=dict(color="#0F766E", width=2.5), marker=dict(size=7))
        fig_jm.update_xaxes(dtick=max(1, len(jm_history) // 10), title_text="Iterasi ke-t")
        fig_jm.update_yaxes(title_text="Nilai J_m")
        fig_jm.update_layout(height=360)
        st.plotly_chart(fig_jm, width="stretch")

    with col_tbl:
        df_show = df_iter.copy()
        df_show["J_m"] = df_show["J_m"].map(lambda v: f"{v:.6f}")
        df_show["Delta_Jm"] = df_show["Delta_Jm"].map(lambda v: "-" if pd.isna(v) else f"{v:.6f}")
        st.dataframe(df_show, width="stretch", hide_index=True, height=360)

    if not u_history or df_output is None or not membership_cols:
        return

    show_per_data = st.checkbox(
        "Tampilkan perubahan nilai keanggotaan setiap data per iterasi",
        value=False,
    )
    if not show_per_data:
        return

    mode = st.radio(
        "Mode Inspeksi Perubahan Data",
        options=["Semua Paket pada Iterasi ke-t", "Lacak Satu Paket Sepanjang Iterasi"],
        horizontal=True,
    )

    if mode == "Semua Paket pada Iterasi ke-t":
        iter_idx = st.slider(
            "Pilih Iterasi ke-t",
            min_value=1,
            max_value=len(u_history),
            value=len(u_history),
        )
        u_curr = u_history[iter_idx - 1]
        dom_curr = np.argmax(u_curr, axis=1) + 1

        df_snap = df_output[["no paket", "outlet tujuan", "berat"]].copy()
        for col_i, col_name in enumerate(membership_cols):
            df_snap[col_name] = np.round(u_curr[:, col_i], 4)

        if iter_idx == 1:
            df_snap["Max_Delta_U"] = "-"
            df_snap["Klaster_Dominan"] = [f"C{d}" for d in dom_curr]
            df_snap["Perpindahan_Klaster"] = "Awal"
        else:
            u_prev = u_history[iter_idx - 2]
            dom_prev = np.argmax(u_prev, axis=1) + 1
            max_delta = np.max(np.abs(u_curr - u_prev), axis=1)
            df_snap["Max_Delta_U"] = [f"{v:.6f}" for v in max_delta]
            df_snap["Klaster_Dominan"] = [f"C{d}" for d in dom_curr]
            df_snap["Perpindahan_Klaster"] = [
                f"C{p} → C{c}" if p != c else "Tetap" for p, c in zip(dom_prev, dom_curr)
            ]

        st.caption(f"Snapshot keanggotaan {len(df_snap)} paket pada iterasi ke-{iter_idx} dari {len(u_history)}.")
        st.dataframe(df_snap, width="stretch", hide_index=True)
    else:
        pkt_list = df_output["no paket"].tolist()
        selected_pkt = st.selectbox("Pilih Nomor Paket yang Dilacak", options=pkt_list)
        pkt_idx = pkt_list.index(selected_pkt)

        pkt_rows = []
        for t_idx, u_mat in enumerate(u_history, start=1):
            u_vec = u_mat[pkt_idx]
            dom_c = int(np.argmax(u_vec)) + 1
            if t_idx == 1:
                delta_u = None
            else:
                delta_u = float(np.max(np.abs(u_vec - u_history[t_idx - 2][pkt_idx])))

            row_dict = {"Iterasi": t_idx}
            for col_i, col_name in enumerate(membership_cols):
                row_dict[col_name] = float(u_vec[col_i])
            row_dict["Max_Delta_U"] = delta_u
            row_dict["Klaster_Dominan"] = f"C{dom_c}"
            pkt_rows.append(row_dict)

        df_pkt_hist = pd.DataFrame(pkt_rows)
        df_melt = df_pkt_hist.melt(
            id_vars=["Iterasi"],
            value_vars=membership_cols,
            var_name="Klaster",
            value_name="Derajat Keanggotaan",
        )

        pcol1, pcol2 = st.columns([1.25, 1.0])
        with pcol1:
            fig_pkt = px.line(
                df_melt,
                x="Iterasi",
                y="Derajat Keanggotaan",
                color="Klaster",
                markers=True,
                range_y=[0, 1.05],
                title=f"Evolusi Keanggotaan Fuzzy Paket {selected_pkt}",
            )
            fig_pkt.update_xaxes(dtick=max(1, len(u_history) // 10), title_text="Iterasi ke-t")
            fig_pkt.update_layout(height=350)
            st.plotly_chart(fig_pkt, width="stretch")

        with pcol2:
            df_pkt_show = df_pkt_hist.copy()
            for col_name in membership_cols:
                df_pkt_show[col_name] = df_pkt_show[col_name].map(lambda v: f"{v:.4f}")
            df_pkt_show["Max_Delta_U"] = df_pkt_show["Max_Delta_U"].map(
                lambda v: "-" if pd.isna(v) else f"{v:.6f}"
            )
            st.dataframe(df_pkt_show, width="stretch", hide_index=True, height=350)
