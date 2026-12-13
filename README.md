<div align="center">

  <img src="./docs/thumbnail.png" alt="Logo Proyek" width="100%">

</div>

## Tentang Proyek

**KAI Logistik Fuzzy C-Means** adalah proyek *data science* berbasis *end-to-end pipeline* yang dirancang untuk mengelompokkan data pengiriman kargo pada loket KAI Logistik menggunakan algoritma **Fuzzy C-Means (FCM)**.

Proyek ini bertujuan untuk membantu optimalisasi penataan ruang muat gerbong kereta api. Dengan memanfaatkan derajat keanggotaan *fuzzy* pada fitur utama pengiriman (`berat`, `Jarak`, `biaya kirim`, dan `Tarif_Efektif_per_Kg`), sistem mampu memetakan paket ke dalam kategori klaster yang jelas sekaligus mengidentifikasi paket kategori transisi/*borderline* sebagai pengisi celah ruang gerbong (*gap filler*).

## Fitur Utama

* **Pembersihan Data & *Feature Engineering***: Normalisasi nama kolom dan teks, perbaikan *typo* tipe kiriman (misalnya `Peket` ke `Paket`), pemisahan kategori non-paket (`Hewan`, `Sepeda Motor`, `Elektronik`), perhitungan fitur `Tarif_Efektif_per_Kg`, serta penyaringan *outlier* menggunakan metode IQR.
* **Klasterisasi *Fuzzy C-Means* (FCM)**: Implementasi algoritma FCM ($C=3$, $m=2.0$, $\epsilon=10^{-5}$, $\text{Iter}_{\max}=100$) dengan pengaman singularitas serta pelabelan klaster deterministik berdasarkan *centroid* `berat`.
* **Validasi Kualitas & Uji Stabilitas**: Evaluasi jumlah klaster $C = 2..5$ menggunakan empat metrik validasi internal (*Partition Coefficient*, *Partition Entropy*, *Silhouette Score*, dan *Davies-Bouldin Index*) beserta uji stabilitas lintas *random seed*.
* **ExDA & *Operational Action Matrix***: Analisis visual menggunakan reduksi dimensi PCA 2D dan pemetaan otomatis ke empat zona penataan gerbong (`BOTTOM_CENTER`, `MIDDLE_LAYER`, `TOP_NEAR_DOOR`, dan `INTERMEDIATE_GAP_FILLER`) yang diekspor ke dalam format `.csv` dan `.json`.

---

## Dokumentasi

* **Notebook Utama (Pipeline 8 Tahap)**: [KAI_Logistik_FCM_Workflow.ipynb](./KAI_Logistik_FCM_Workflow.ipynb)
* **Notebook Laporan PDF & Pengujian Output**: [KAI_Logistik_FCM_Laporan_PDF.ipynb](./KAI_Logistik_FCM_Laporan_PDF.ipynb)
* **Dataset Observasi (Dummy)**: [dummy_observasi_kai_logistik.csv](./data/dummy_observasi_kai_logistik.csv)
* **Hasil Klasterisasi (CSV)**: [hasil_klaster_kai_logistik.csv](./outdir/hasil_klaster_kai_logistik.csv)
* **Hasil Klasterisasi & Metrik (JSON)**: [hasil_klaster_kai_logistik.json](./outdir/hasil_klaster_kai_logistik.json)

---

## Arsitektur dan Teknologi

* **Python 3** & **Jupyter Notebook** — Lingkungan eksekusi utama *pipeline* analisis data
* **NumPy** & **Pandas** — Pengolahan dataset observasi dan implementasi matematis algoritma *Fuzzy C-Means*
* **Scikit-learn** — Reduksi dimensi (`PCA`) serta evaluasi metrik klaster (`silhouette_score`, `davies_bouldin_score`)
* **Matplotlib** & **Seaborn** — Visualisasi *Exploratory Data Analysis* (EDA) dan *Explanatory Data Analysis* (ExDA)

---

## Struktur Repositori

```text
├── .github/
│   └── workflows/                        # Konfigurasi GitHub dan CI/CD
├── data/
│   └── dummy_observasi_kai_logistik.csv  # Dataset observasi loket KAI Logistik
├── docs/
│   └── thumbnail.png                     # Banner/thumbnail proyek
├── outdir/
│   ├── hasil_klaster_kai_logistik.csv    # Output hasil klasterisasi (CSV)
│   └── hasil_klaster_kai_logistik.json   # Output hasil klasterisasi & metrik (JSON)
├── KAI_Logistik_FCM_Workflow.ipynb       # Notebook pipeline utama (8 tahap)
├── CONTRIBUTING.md                       # Panduan kontribusi
├── LICENSE                               # Lisensi proyek (MIT License)
├── .gitignore                            # File dan folder yang diabaikan Git
└── README.md                             # Dokumentasi utama proyek
```

---

## Cara Menjalankan di Lokal

### Prasyarat

Pastikan perangkat telah memiliki:

* Python 3.8+ dan `pip`
* Jupyter Notebook atau JupyterLab (atau ekstensi Jupyter di VS Code)
* Library Python: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`

### Instalasi

Clone repository:

```bash
git clone https://github.com/EkoRamadn/kai-logistik-fuzzy-c-means.git
cd kai-logistik-fuzzy-c-means
```

Instal seluruh dependensi Python yang diperlukan:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Pengembangan

Jalankan Jupyter Notebook untuk membuka dan mengeksekusi seluruh tahapan *pipeline* secara interaktif:

```bash
jupyter notebook KAI_Logistik_FCM_Workflow.ipynb
```

Setelah seluruh sel pada notebook dijalankan (*Run All*), hasil klasterisasi akan otomatis tersimpan ke direktori `outdir/` dalam format `.csv` dan `.json`.

Untuk membuat dokumen pelaporan PDF, jalankan notebook utama terlebih dahulu, lalu buka dan jalankan semua sel pada `KAI_Logistik_FCM_Laporan_PDF.ipynb`. Notebook laporan menguji konsistensi hasil JSON/CSV sebelum membuat PDF lengkap di `outdir/laporan_hasil_program_kai_logistik.pdf`.

---

## Kontribusi

Kontribusi terhadap proyek sangat terbuka.

Sebelum membuat perubahan atau mengirimkan Pull Request, silakan baca [CONTRIBUTING.md](CONTRIBUTING.md) untuk mengetahui panduan dan standar kontribusi yang berlaku.

## Lisensi

Proyek ini menggunakan lisensi yang tercantum dalam [LICENSE](LICENSE).
