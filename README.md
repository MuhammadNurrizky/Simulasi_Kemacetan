# DSS Prediksi Arus Lalu Lintas

Aplikasi Streamlit dari notebook `main (2).ipynb` untuk memprediksi **Derajat
Kejenuhan (DJ)** per jam pada arah `Arah_Cawang` dan `Arah_Slipi`, dilengkapi
dashboard statistik yang menunjukkan kapan kemacetan efektif terjadi.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi memprioritaskan dataset lokal `data/dummy_agregat_sep_des.csv`.
Jika file lokal tidak tersedia, aplikasi mengambil dataset dari Google Drive
menggunakan `GOOGLE_DRIVE_FILE_ID` di `.env`. Untuk mengganti sumber CSV secara
eksplisit, isi `DATASET_PATH`:

```env
GOOGLE_DRIVE_FILE_ID=ID_FILE_GOOGLE_DRIVE_ANDA
# DATASET_PATH=data/dataset-lain.csv
```

## Isi aplikasi

- **Rail kiri — Prediksi DJ**: `Tanggal Historis` dibatasi otomatis pada rentang
  tanggal dataset, lalu `Tanggal Prediksi` wajib setelah tanggal akhir tersebut.
  Hari dan akhir pekan diturunkan dari Tanggal Prediksi. Tanggal
  hanya menjadi konteks UI; model tetap memakai fitur `hari` dan `akhir_pekan`,
  bukan tanggal sebagai fitur. Konteks Tanggal Historis memberi tanda rentang
  data dan peringatan untuk tanggal merah/akhir pekan.
- **Dashboard kanan**:
  - **Peta jam × hari** — rata-rata DJ per jam dan hari (Sabtu–Minggu dibingkai
    karena polanya berbeda).
  - **Profil per jam** — kurva rata-rata DJ kedua arah dengan ambang 0,85.
  - **Jendela efektif** — rentang jam ketika prediksi paling berguna, per arah
    dan per hari kerja/akhir pekan, plus puncaknya.
  - **Model & validasi** — metrik holdout kronologis 80/20 per arah, kurva
    aktual vs prediksi, kepentingan fitur, dan tabel tuning.

## Catatan metodologi

Preprocessing mengikuti notebook: waktu dinormalisasi ke `Asia/Jakarta`, hanya
periode lengkap 3.600 detik yang dipakai, data dideduplikasi per waktu-arah,
kemudian dibuat grid jam penuh tanpa imputasi celah. Fitur model adalah `jam`,
`hari`, `akhir_pekan`, dan `dj_1jam_lalu`. Tanggal input hanya dipakai untuk
menurunkan `hari` dan `akhir_pekan`, bukan untuk melatih atau memengaruhi model
sebagai tanggal kalender. Random Forest dipakai sebagai model
deployment; split validasi kini kronologis (80% awal melatih, 20% terakhir
menguji) per arah agar metrik mencerminkan pemakaian nyata.

## Sumber data & aset

- Dataset: `data/dummy_agregat_sep_des.csv` (observasi 15 Sep 2026 – 31 Des 2026 WIB); rentang UI dibaca otomatis dari CSV.
- Jam yang tersedia di data: 05, 08–22 WIB (00–04, 06–07, 23 tidak ada data).
- Foto latar: `static/pexels-photo-20530375.jpg` (aset yang disediakan pengguna).
- Font: Barlow & Barlow Condensed, di-self-host di `static/fonts/`.
