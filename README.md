# DSS Prediksi Arus Lalu Lintas

Aplikasi Streamlit dari notebook `main (2).ipynb` untuk memprediksi **Derajat
Kejenuhan (DJ)** per jam pada arah `Arah_Cawang` dan `Arah_Slipi`, dilengkapi
dashboard statistik yang menunjukkan kapan kemacetan efektif terjadi.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

File `.env` sudah berisi `GOOGLE_DRIVE_FILE_ID`; aplikasi otomatis mengambil
dataset dari Google Drive. Tanpa `.env`, isi variabel berikut:

```env
GOOGLE_DRIVE_FILE_ID=ID_FILE_GOOGLE_DRIVE_ANDA
```

## Isi aplikasi

- **Rail kiri — Prediksi DJ**: arah, jam (0–23 WIB), hari, dan DJ satu jam
  sebelumnya. Hasil tampil sebagai angka DJ, status Jenuh/Tidak Jenuh, dan gauge
  ambang 0,85.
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
`hari`, `akhir_pekan`, dan `dj_1jam_lalu`. Random Forest dipakai sebagai model
deployment; split validasi kini kronologis (80% awal melatih, 20% terakhir
menguji) per arah agar metrik mencerminkan pemakaian nyata.

## Sumber data & aset

- Dataset: Google Drive (ID di `.env`), observasi 19 Nov 2026 – 2 Feb 2027 WIB.
- Jam yang tersedia di data: 05, 08–22 WIB (00–04, 06–07, 23 tidak ada data).
- Foto latar: `static/pexels-photo-20530375.jpg` (aset yang disediakan pengguna).
- Font: Barlow & Barlow Condensed, di-self-host di `static/fonts/`.
