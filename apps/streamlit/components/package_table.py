"""Komponen daftar paket, filter, dan detail derajat keanggotaan fuzzy."""

import pandas as pd
import plotly.express as px
import streamlit as st


def render_package_explorer(df_output: pd.DataFrame, membership_cols: list[str]) -> None:
    """Menampilkan tabel paket yang dapat difilter serta panel detail paket terpilih."""
    fcol1, fcol2, fcol3 = st.columns([2, 1.5, 1.5])
    with fcol1:
        search_q = st.text_input("Cari Nomor Paket atau Tujuan", placeholder="Contoh: PKT0001 atau Tegal")
    with fcol2:
        zone_options = sorted(df_output["Kode_Zona_Gerbong"].unique().tolist())
        selected_zones = st.multiselect("Filter Zona Gerbong", options=zone_options, default=zone_options)
    with fcol3:
        cluster_options = sorted(df_output["Label_Klaster"].unique().tolist())
        selected_clusters = st.multiselect("Filter Label Klaster", options=cluster_options, default=cluster_options)

    filtered = df_output[
        df_output["Kode_Zona_Gerbong"].isin(selected_zones)
        & df_output["Label_Klaster"].isin(selected_clusters)
    ].copy()

    if search_q.strip():
        q = search_q.strip().lower()
        mask = (
            filtered["no paket"].astype(str).str.lower().str.contains(q, na=False)
            | filtered["outlet tujuan"].astype(str).str.lower().str.contains(q, na=False)
        )
        filtered = filtered[mask]

    st.caption(f"Menampilkan {len(filtered)} dari {len(df_output)} paket.")

    display_cols = [
        "no paket",
        "outlet tujuan",
        "koli",
        "berat",
        "biaya kirim",
        "Jarak",
        "Tarif_Efektif_per_Kg",
        "Label_Klaster",
        "Kode_Zona_Gerbong",
        "Rekomendasi_Penataan",
        "Alasan_Operasional",
    ]
    st.dataframe(filtered[display_cols], width="stretch", hide_index=True)

    if filtered.empty:
        st.info("Tidak ada paket yang cocok dengan filter saat ini.")
        return

    st.divider()
    st.subheader("Detail Keanggotaan Fuzzy per Paket")
    selected_pkt = st.selectbox("Pilih Nomor Paket", options=filtered["no paket"].tolist())
    row = filtered[filtered["no paket"] == selected_pkt].iloc[0]

    dcol1, dcol2 = st.columns([1.1, 1.2])
    with dcol1:
        st.markdown(
            f"""
            - **Nomor Paket:** `{row['no paket']}`
            - **Tujuan:** {row['outlet tujuan']}
            - **Koli / Berat:** {int(row['koli'])} koli / {row['berat']:,.1f} kg
            - **Biaya Kirim:** Rp {row['biaya kirim']:,.0f} (`Rp {row['Tarif_Efektif_per_Kg']:,.0f}/kg`)
            - **Jarak:** {row['Jarak']:,.0f} km
            - **Klaster:** {row['Label_Klaster']}
            - **Zona Gerbong:** `{row['Kode_Zona_Gerbong']}` — {row['Rekomendasi_Penataan']}
            - **Alasan Operasional:** `{row['Alasan_Operasional']}`
            """
        )

    with dcol2:
        mem_df = pd.DataFrame(
            {
                "Klaster": membership_cols,
                "Derajat Keanggotaan": [float(row[c]) for c in membership_cols],
            }
        )
        fig_mem = px.bar(
            mem_df,
            x="Derajat Keanggotaan",
            y="Klaster",
            orientation="h",
            text_auto=".4f",
            range_x=[0, 1.05],
            title=f"Profil Keanggotaan Fuzzy ({row['no paket']})",
        )
        fig_mem.update_layout(height=280, yaxis_title="", xaxis_title="Derajat Keanggotaan (u)")
        st.plotly_chart(fig_mem, width="stretch")
