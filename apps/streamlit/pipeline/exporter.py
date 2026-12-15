"""Utilitas ekspor hasil klasterisasi ke CSV, JSON, dan laporan PDF lengkap."""

from datetime import datetime
import io
import json
import math
import textwrap
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

from .action_matrix import ZONES

NAVY = "#17324D"
BLUE = "#2563EB"
LIGHT = "#EEF3F8"


def build_csv_bytes(df_output: pd.DataFrame) -> bytes:
    """Mengonversi DataFrame hasil klasterisasi menjadi bytes CSV (UTF-8)."""
    return df_output.to_csv(index=False).encode("utf-8-sig")


def build_json_bytes(payload: dict) -> bytes:
    """Mengonversi payload hasil & metrik menjadi bytes JSON (UTF-8)."""
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def _classify_metric(value: float, higher_is_better: bool) -> str:
    score = float(value)
    if higher_is_better:
        if score > 0.70:
            return "Sangat baik"
        if score >= 0.50:
            return "Baik"
        if score >= 0.25:
            return "Cukup/moderat"
        return "Lemah"

    if score < 0.25:
        return "Sangat baik"
    if score < 0.50:
        return "Baik"
    if score <= 0.70:
        return "Cukup/moderat"
    return "Lemah"


def _run_contract_checks(
    df_output: pd.DataFrame,
    payload: dict,
    membership_cols: list[str],
) -> tuple[pd.DataFrame, int, int]:
    """Menjalankan pengujian kontrak keluaran sebelum membuat laporan PDF."""
    params = payload.get("parameters", {})
    metrics = payload.get("validation_metrics", {})
    reported_zone_counts = payload.get("summary_counts", {})
    c_val = int(params.get("C", len(membership_cols)))

    checks = []

    def record(desc: str, ok: bool) -> None:
        checks.append({"Pengujian": desc, "Status": "LULUS" if ok else "GAGAL"})

    # 1. Skema & ID paket unik
    ok_schema = (
        len(df_output) > 0
        and len(payload.get("packages", [])) == len(df_output)
        and df_output["no paket"].nunique() == len(df_output)
        and bool(df_output["kiriman"].eq("Paket").all())
    )
    record("Kolom keluaran lengkap, data tidak kosong, dan ID paket unik.", ok_schema)

    # 2. Nilai keanggotaan fuzzy [0, 1] dan berjumlah 1
    mem_df = df_output[membership_cols].apply(pd.to_numeric, errors="coerce")
    ok_mem = (
        bool(mem_df.notna().all().all())
        and bool(((mem_df >= 0) & (mem_df <= 1)).all().all())
        and all(math.isclose(float(t), 1.0, abs_tol=0.002) for t in mem_df.sum(axis=1))
    )
    record("Nilai keanggotaan terisi, berada pada [0, 1], dan berjumlah satu.", ok_mem)

    # 3. Ringkasan zona valid & konsisten
    actual_zones = df_output["Kode_Zona_Gerbong"].value_counts().to_dict()
    ok_zones = (
        set(actual_zones).issubset(set(ZONES))
        and {k: int(v) for k, v in reported_zone_counts.items()} == actual_zones
        and sum(actual_zones.values()) == len(df_output)
    )
    record("Kode zona valid dan hitungannya sama dengan ringkasan JSON.", ok_zones)

    # 4. Parameter inti model
    ok_params = (
        c_val >= 2
        and float(params.get("m", 0)) > 1.0
        and int(params.get("iterations", 0)) > 0
        and isinstance(params.get("converged"), bool)
    )
    record("Parameter inti model tersedia dan jumlah klaster konsisten.", ok_params)

    # 5. Rentang matematis metrik validasi
    pc = float(metrics.get("partition_coefficient_pc", -1))
    pe = float(metrics.get("partition_entropy_pe", -1))
    sil = float(metrics.get("silhouette_score", -2))
    dbi = float(metrics.get("davies_bouldin_index", -1))
    ok_metrics = (
        (1.0 / max(c_val, 2) - 1e-6) <= pc <= 1.0 + 1e-6
        and 0.0 <= pe <= math.log(max(c_val, 2)) + 1e-6
        and -1.0 <= sil <= 1.0
        and dbi >= 0.0
    )
    record("Metrik validasi berada di rentang matematis yang diharapkan.", ok_metrics)

    # 6. Kolom operasional tidak kosong
    req_op = ["no paket", "Label_Klaster", "Kode_Zona_Gerbong", "Rekomendasi_Penataan"]
    ok_op = bool(df_output[req_op].astype(str).ne("").all().all())
    record("Kolom operasional utama tidak kosong pada setiap paket.", ok_op)

    passed = sum(1 for r in checks if r["Status"] == "LULUS")
    failed = len(checks) - passed
    return pd.DataFrame(checks), passed, failed


def _add_footer(fig, section: str, page_counter: list[int]) -> None:
    page_counter[0] += 1
    fig.text(0.04, 0.025, section, fontsize=8, color="#526273")
    fig.text(0.96, 0.025, f"Halaman {page_counter[0]}", ha="right", fontsize=8, color="#526273")


def _add_heading(fig, title: str, subtitle: str | None = None) -> None:
    fig.text(0.05, 0.94, title, fontsize=18, fontweight="bold", color=NAVY)
    if subtitle:
        fig.text(0.05, 0.905, subtitle, fontsize=9, color="#526273")


def build_pdf_bytes(
    df_output: pd.DataFrame,
    payload: dict,
    membership_cols: list[str] | None = None,
    dataset_name: str = "Streamlit Upload / Dataset Aktif",
) -> bytes:
    """Membuat laporan PDF lengkap (ringkasan, validasi & uji, serta Lampiran A–C) dalam bytes."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    mem_cols = membership_cols or [c for c in df_output.columns if c.startswith("u")]
    test_table, passed_count, failed_count = _run_contract_checks(df_output, payload, mem_cols)
    total_tests = passed_count + failed_count

    params = payload.get("parameters", {})
    metrics = payload.get("validation_metrics", {})
    page_counter = [0]
    buf = io.BytesIO()

    # Format salinan DataFrame untuk tampilan tabel rapi
    df_disp = df_output.copy()
    for col in ["berat", "Jarak", "Tarif_Efektif_per_Kg", "biaya kirim"]:
        if col in df_disp.columns:
            df_disp[col] = df_disp[col].map(lambda v: f"{float(v):,.2f}" if col == "Tarif_Efektif_per_Kg" else f"{float(v):,.1f}" if col == "berat" else f"{float(v):,.0f}")
    for col in [*mem_cols, "PC1", "PC2"]:
        if col in df_disp.columns:
            df_disp[col] = df_disp[col].map(lambda v: f"{float(v):.4f}")

    with PdfPages(buf) as pdf:
        # Halaman 1: Ringkasan Eksekutif
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        fig.text(0.06, 0.925, "KAI LOGISTIK", fontsize=11, color=BLUE, fontweight="bold")
        fig.text(0.06, 0.855, "Laporan Hasil Klasterisasi", fontsize=24, color=NAVY, fontweight="bold")
        fig.text(
            0.06,
            0.81,
            "Fuzzy C-Means | Ringkasan eksekutif dan hasil pengujian",
            fontsize=12,
            color="#526273",
        )
        fig.add_artist(
            plt.Line2D([0.06, 0.94], [0.775, 0.775], transform=fig.transFigure, color="#CBD5E1", linewidth=0.9)
        )

        month_names = [
            "Januari", "Februari", "Maret", "April", "Mei", "Juni",
            "Juli", "Agustus", "September", "Oktober", "November", "Desember",
        ]
        now = datetime.now()
        date_label = f"{now.day} {month_names[now.month - 1]} {now.year}"
        fig.text(0.06, 0.74, f"Tanggal laporan: {date_label}", fontsize=8.5, color="#334155")
        fig.text(0.06, 0.71, f"Sumber data: {dataset_name}", fontsize=8.5, color="#334155")

        fig.text(0.06, 0.635, "Ringkasan utama", fontsize=12, color=NAVY, fontweight="bold")
        cards = [
            ("Paket dianalisis", f"{len(df_output):,}"),
            ("Jumlah klaster", str(params.get("C", "-"))),
            ("Konvergensi model", "Tercapai" if params.get("converged") else "Tidak tercapai"),
            ("Pengujian lulus", f"{passed_count} dari {total_tests}"),
        ]
        for idx, (label, value) in enumerate(cards):
            row, col = divmod(idx, 2)
            x = 0.06 + col * 0.21
            y = 0.49 - row * 0.14
            fig.add_artist(
                plt.Rectangle(
                    (x, y),
                    0.195,
                    0.105,
                    transform=fig.transFigure,
                    facecolor="#F5F7FA",
                    edgecolor="#D8E0E8",
                    linewidth=0.7,
                )
            )
            fig.text(x + 0.012, y + 0.069, label, fontsize=8, color="#526273")
            fig.text(x + 0.012, y + 0.022, value, fontsize=14, color=BLUE, fontweight="bold")

        fig.text(0.51, 0.635, "Jumlah paket per zona penataan", fontsize=12, color=NAVY, fontweight="bold")
        zone_counts = df_output["Kode_Zona_Gerbong"].value_counts().reindex(ZONES, fill_value=0)
        zone_labels = ["Dasar - tengah", "Lapisan tengah", "Atas/dekat pintu", "Zona fleksibel"]
        ax = fig.add_axes([0.59, 0.34, 0.34, 0.26])
        bars = ax.barh(
            zone_labels,
            zone_counts.values,
            color=["#17324D", "#2563EB", "#4D7DC4", "#94A3B8"],
            height=0.62,
        )
        ax.invert_yaxis()
        ax.set_xlim(0, max(int(zone_counts.max()), 1) + 2)
        ax.set_xlabel("Jumlah paket", fontsize=8, color="#526273", labelpad=5)
        ax.tick_params(axis="y", labelsize=8, length=0, pad=5, colors="#334155")
        ax.tick_params(axis="x", labelsize=7, colors="#64748B")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.grid(axis="x", color="#E2E8F0", linewidth=0.7)
        ax.set_axisbelow(True)
        for bar, count in zip(bars, zone_counts.values):
            ax.text(count + 0.12, bar.get_y() + bar.get_height() / 2, str(count), va="center", fontsize=8, color=NAVY)

        fig.text(0.06, 0.275, "Parameter dan pemrosesan", fontsize=11, color=NAVY, fontweight="bold")
        fig.text(
            0.06,
            0.235,
            f"Klaster: {params.get('C')} | m: {params.get('m')} | "
            f"epsilon: {params.get('epsilon')} | Iterasi: {params.get('iterations')}",
            fontsize=9,
            color="#334155",
        )
        fig.text(
            0.06,
            0.195,
            f"Kiriman non-paket dipisahkan: {payload.get('non_paket_separated', 0)} | "
            f"Outlier IQR tersaring: {payload.get('outliers_filtered_iqr', 0)}",
            fontsize=9,
            color="#334155",
        )
        fig.add_artist(
            plt.Line2D([0.06, 0.94], [0.145, 0.145], transform=fig.transFigure, color="#CBD5E1", linewidth=0.7)
        )
        fig.text(
            0.06,
            0.105,
            "Catatan: metrik validasi merupakan ukuran internal dan bukan jaminan kinerja operasional.",
            fontsize=8,
            color="#526273",
        )
        _add_footer(fig, "Ringkasan eksekutif", page_counter)
        pdf.savefig(fig)
        plt.close(fig)

        # Halaman 2: Validasi Model dan Pengujian
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.patch.set_facecolor("white")
        _add_heading(fig, "Validasi model dan pengujian", "Metrik dan hasil pengujian kontrak keluaran")

        metric_definitions = [
            (
                "Partition Coefficient (PC)",
                "partition_coefficient_pc",
                True,
                "Nilai lebih tinggi lebih baik; mendekati 1 berarti keanggotaan makin terpusat.",
            ),
            (
                "Partition Entropy (PE)",
                "partition_entropy_pe",
                False,
                "Nilai lebih rendah lebih baik; mendekati 0 berarti keanggotaan makin tegas.",
            ),
            (
                "Silhouette Score",
                "silhouette_score",
                True,
                "Nilai lebih tinggi lebih baik; sekitar 0 berarti tumpang tindih, nilai negatif perlu ditinjau.",
            ),
            (
                "Davies-Bouldin Index",
                "davies_bouldin_index",
                False,
                "Nilai lebih rendah lebih baik; mendekati 0 berarti klaster makin kompak dan terpisah.",
            ),
        ]
        metric_rows = [
            [
                name,
                f"{float(metrics.get(key, 0.0)):.4f}",
                _classify_metric(float(metrics.get(key, 0.0)), higher),
                textwrap.fill(desc, width=54),
            ]
            for name, key, higher, desc in metric_definitions
        ]
        ax_metrics = fig.add_axes([0.06, 0.60, 0.88, 0.27])
        ax_metrics.axis("off")
        table = ax_metrics.table(
            cellText=metric_rows,
            colLabels=["Metrik", "Nilai", "Penilaian", "Deskripsi"],
            colWidths=[0.22, 0.12, 0.17, 0.49],
            cellLoc="left",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.8)
        for (row, _), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor(NAVY)
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("bold")
            elif row % 2 == 0:
                cell.set_facecolor(LIGHT)

        rating_colors = {
            "Sangat baik": "#166534",
            "Baik": "#1D4ED8",
            "Cukup/moderat": "#854D0E",
            "Lemah": "#B91C1C",
        }
        for row_idx, row_data in enumerate(metric_rows, start=1):
            rcell = table[(row_idx, 2)]
            rcell.get_text().set_color(rating_colors[row_data[2]])
            rcell.get_text().set_fontweight("bold")

        fig.text(0.06, 0.56, "Hasil pengujian otomatis", fontsize=12, color=NAVY, fontweight="bold")
        ax_tests = fig.add_axes([0.06, 0.14, 0.88, 0.38])
        ax_tests.axis("off")
        test_tbl = ax_tests.table(
            cellText=test_table.values,
            colLabels=test_table.columns,
            colWidths=[0.82, 0.18],
            cellLoc="left",
            loc="center",
        )
        test_tbl.auto_set_font_size(False)
        test_tbl.set_fontsize(8.5)
        test_tbl.scale(1, 1.4)
        for (row, _), cell in test_tbl.get_celld().items():
            if row == 0:
                cell.set_facecolor(NAVY)
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("bold")
            elif row % 2 == 0:
                cell.set_facecolor(LIGHT)

        fig.text(
            0.06,
            0.09,
            f"Kesimpulan uji: {passed_count} lulus, {failed_count} gagal. "
            "Label mutu memakai rentang heuristik yang diberikan, bukan ambang baku universal.",
            fontsize=8,
            color="#526273",
        )
        _add_footer(fig, "Validasi dan pengujian", page_counter)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Halaman Lampiran A, B, C (Paginated 14 baris/halaman)
        def add_detail_pages(title: str, columns: list[str], widths: list[float], section: str) -> None:
            page_size = 14
            wrap_cols = {"outlet tujuan", "Label_Klaster", "Rekomendasi_Penataan", "Alasan_Operasional"}
            for start in range(0, len(df_disp), page_size):
                chunk = df_disp.iloc[start : start + page_size][columns].copy()
                for col in chunk.columns:
                    if col in wrap_cols:
                        chunk[col] = chunk[col].map(lambda val: textwrap.fill(str(val), width=24))
                fig_d = plt.figure(figsize=(11.69, 8.27))
                fig_d.patch.set_facecolor("white")
                _add_heading(fig_d, title, f"Paket {start + 1}–{start + len(chunk)} dari {len(df_disp)}")
                ax_d = fig_d.add_axes([0.035, 0.10, 0.93, 0.76])
                ax_d.axis("off")
                dtbl = ax_d.table(
                    cellText=chunk.values,
                    colLabels=columns,
                    colWidths=widths,
                    cellLoc="left",
                    loc="center",
                )
                dtbl.auto_set_font_size(False)
                dtbl.set_fontsize(7.2)
                dtbl.scale(1, 1.55)
                for (row, _), cell in dtbl.get_celld().items():
                    if row == 0:
                        cell.set_facecolor(NAVY)
                        cell.get_text().set_color("white")
                        cell.get_text().set_fontweight("bold")
                    elif row % 2 == 0:
                        cell.set_facecolor(LIGHT)
                _add_footer(fig_d, section, page_counter)
                pdf.savefig(fig_d, bbox_inches="tight")
                plt.close(fig_d)

        add_detail_pages(
            "Lampiran A — Data pengiriman",
            ["no paket", "outlet tujuan", "kiriman", "koli", "berat", "biaya kirim", "Jarak", "Tarif_Efektif_per_Kg"],
            [0.09, 0.16, 0.08, 0.05, 0.08, 0.13, 0.09, 0.22],
            "Data pengiriman",
        )

        # Lebar kolom Lampiran B adaptif terhadap jumlah klaster C
        mem_width_total = 0.36
        mem_w = mem_width_total / max(len(mem_cols), 1)
        b_cols = ["no paket", *mem_cols, "PC1", "PC2", "Label_Klaster"]
        b_widths = [0.10, *([mem_w] * len(mem_cols)), 0.10, 0.10, 0.34]
        add_detail_pages(
            "Lampiran B — Keanggotaan dan hasil klaster",
            b_cols,
            b_widths,
            "Keanggotaan dan klaster",
        )

        add_detail_pages(
            "Lampiran C — Rekomendasi operasional",
            ["no paket", "Kode_Zona_Gerbong", "Rekomendasi_Penataan", "Alasan_Operasional"],
            [0.13, 0.24, 0.30, 0.33],
            "Rekomendasi operasional",
        )

    buf.seek(0)
    return buf.getvalue()
