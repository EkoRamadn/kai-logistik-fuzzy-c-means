# Aplikasi Web Streamlit — KAI Logistik Fuzzy C-Means

Antarmuka web interaktif berbasis **Streamlit** untuk menjalankan pipeline klasterisasi **Fuzzy C-Means (FCM)** pada data pengiriman kargo KAI Logistik tanpa mengubah isi notebook [KAI_Logistik_FCM_Workflow.ipynb](../../KAI_Logistik_FCM_Workflow.ipynb).

---

## 1. Struktur Folder

```text
apps/streamlit/
├── README.md                  # Panduan penggunaan dan cara menjalankan aplikasi
├── app.py                     # Entry point utama aplikasi Streamlit
├── requirements.txt           # Daftar dependensi Python
├── pipeline/
│   ├── __init__.py
│   ├── preprocessing.py       # Validasi kolom, cleaning, Tarif_Efektif_per_Kg, & filter IQR
│   ├── fcm.py                 # Algoritma FCM, validasi C=2..5, stabilitas seed, & riwayat U
│   ├── action_matrix.py       # Pemetaan 4 zona gerbong, PCA 2D, & payload JSON
│   └── exporter.py            # Generator ekspor CSV, JSON, dan laporan PDF lengkap
└── components/
    ├── __init__.py
    ├── sidebar.py             # Kontrol sumber dataset & hyperparameter FCM
    ├── charts.py              # Grafik zona, validasi, PCA 2D, distribusi, & konvergensi iterasi
    └── package_table.py       # Pencarian, filter zona/klaster, & detail keanggotaan paket
```

---

## 2. Prasyarat & Instalasi

Pastikan Python **3.10+** (atau **Conda**) sudah terpasang.

### Menggunakan `pip` (Python Global / Virtualenv)
```bash
pip install -r apps/streamlit/requirements.txt
```

### Menggunakan Conda
Jika menggunakan environment baru:
```bash
conda create -n kai-fcm python=3.11 -y
conda activate kai-fcm
pip install -r apps/streamlit/requirements.txt
```
Atau jika sudah memiliki environment Conda:
```bash
conda activate nama_env_kamu
pip install -r apps/streamlit/requirements.txt
```

---

## 3. Cara Menjalankan Aplikasi

Dari **root repositori** (`kai-logistik-fuzzy-c-means/`):
```bash
streamlit run apps/streamlit/app.py
```

Atau jika dijalankan dari dalam folder `apps/streamlit/`:
```bash
streamlit run app.py
```

Setelah perintah dijalankan, buka URL lokal yang muncul di terminal (biasanya `http://localhost:8501`).

---

## 4. Panduan Penggunaan

### A. Sidebar (Input Data & Parameter)
1. **Sumber Dataset**:
   - **Dataset Bawaan**: memilih antara `data/data-observasi-manipulasi.csv` atau `data/dummy_observasi_kai_logistik.csv`.
   - **Upload File CSV**: mengunggah file CSV observasi baru.
2. **Parameter Fuzzy C-Means**:
   - **Jumlah Klaster (`C`)**: `2` – `5` (default `3`).
   - **Fuzzifier (`m`)**: `1.5` – `3.0` (default `2.0`).
   - **Ambang Keanggotaan Dominan**: `0.50` – `0.80` (default `0.60`).
   - **Pengaturan Lanjutan**: `epsilon` (default `1e-5`), `Maksimum Iterasi` (default `100`), `Random Seed` (default `42`), dan `Ambang Selisih Borderline` (default `0.15`).
3. Klik **"Jalankan Analisis"** untuk memproses ulang dengan konfigurasi terbaru.

### B. Format Kolom Wajib CSV
Jika mengunggah file CSV sendiri, pastikan memiliki 7 kolom berikut:
- `no paket`
- `outlet tujuan`
- `kiriman`
- `koli`
- `berat`
- `biaya kirim`
- `Jarak`

### C. Fitur di Setiap Tab
1. **Ringkasan & Validasi**:
   - Kartu ringkasan jumlah paket dianalisis, non-paket dipisahkan, outlier IQR disaring, dan status konvergensi.
   - Grafik alokasi zona penataan gerbong (`BOTTOM_CENTER`, `MIDDLE_LAYER`, `TOP_NEAR_DOOR`, `INTERMEDIATE_GAP_FILLER`).
   - Metrik validasi (`PC`, `PE`, `Silhouette Score`, `Davies-Bouldin Index`), perbandingan `C = 2..5`, dan uji stabilitas random seed.
   - **Riwayat Konvergensi Iterasi ($J_m$)**: kurva nilai $J_m$ per iterasi beserta opsi **"Tampilkan perubahan nilai keanggotaan setiap data per iterasi"** untuk melihat snapshot seluruh paket pada iterasi ke-$t$ atau melacak evolusi satu paket sepanjang iterasi.
2. **Visualisasi PCA & EDA**:
   - Scatter plot PCA 2D interaktif dengan posisi centroid, profil centroid skala asli, distribusi fitur utama per zona, dan ringkasan filter IQR.
3. **Daftar & Detail Paket**:
   - Pencarian berdasarkan `no paket` atau `outlet tujuan`, filter zona/klaster, serta grafik derajat keanggotaan *fuzzy* untuk paket terpilih.
4. **Ekspor & Laporan**:
   - Tombol unduh langsung dalam format **`.CSV`**, **`.JSON`**, dan **`.PDF`** (laporan lengkap berisi ringkasan eksekutif, validasi & pengujian kontrak otomatis, serta Lampiran A–C).
