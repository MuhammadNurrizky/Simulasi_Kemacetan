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
menggunakan `GOOGLE_DRIVE_FILE_ID` di `.env`
(saat ini `17PqAZQGPji5Qr81woETmZQ5kPO-vepCt`). Untuk mengganti sumber CSV secara
eksplisit, isi `DATASET_PATH`:

```env
GOOGLE_DRIVE_FILE_ID=ID_FILE_GOOGLE_DRIVE_ANDA
# DATASET_PATH=data/dataset-lain.csv
```

Di **Streamlit Community Cloud** tidak ada file `.env`; isi nilainya lewat
**Settings → Secrets** (`app.py` membaca `st.secrets` sebagai fallback):

```toml
GOOGLE_DRIVE_FILE_ID = "17PqAZQGPji5Qr81woETmZQ5kPO-vepCt"
```

## Deploy (Streamlit Community Cloud)

1. Push repo ini ke GitHub (`.env` dan `.streamlit/secrets.toml` tidak ikut
   karena sudah masuk `.gitignore`).
2. Buka `share.streamlit.io` → **New app** → pilih repo, branch `main`, dan
   `app.py` sebagai entrypoint.
3. Tambahkan secret `GOOGLE_DRIVE_FILE_ID` seperti di atas, lalu **Deploy**.

Catatan: training pertama memakan waktu ~1–2 menit (split + tuning 4 model per
arah) dan di-cache per sesi server; kunjungan berikutnya cepat.

## Isi aplikasi

- **Rail kiri — Prediksi DJ**: `Tanggal Prediksi` (masa depan), arah, jam
  (0–23 WIB), dan DJ satu jam sebelumnya. Hari dan akhir pekan diturunkan dari
  Tanggal Prediksi untuk konteks UI; tanggal tidak menjadi fitur model. Hasil
  tampil sebagai angka DJ, status Jenuh/Tidak Jenuh, dan gauge ambang 0,85.
- **Dashboard kanan** (dipengaruhi satu filter tanggal historis di kanan atas):
  - **Peta jam × hari** — rata-rata DJ per jam dan hari (Sabtu–Minggu dibingkai
    karena polanya berbeda).
  - **Profil per jam** — kurva rata-rata DJ kedua arah dengan ambang 0,85 dan
    tabel ringkasan per jam.
  - **Jendela efektif** — rentang jam ketika prediksi paling berguna, per arah
    dan per hari kerja/akhir pekan, untuk rentang tanggal yang difilter.
  - **Model & validasi** — metrik uji 80/20 per arah (stratified per akhir
    pekan) untuk empat model kandidat (SARIMAX, SVR, Random Forest, MLP), tabel
    perbandingan per arah diurutkan berdasarkan R², kurva aktual vs prediksi yang
    bisa dipilih per model & arah, kepentingan fitur, dan tabel tuning per model.

## Catatan metodologi

Preprocessing mengikuti notebook: waktu dinormalisasi ke `Asia/Jakarta`, hanya
periode lengkap 3.600 detik yang dipakai, data dideduplikasi per waktu-arah,
kemudian dibuat grid jam penuh tanpa imputasi celah. Fitur model adalah `jam`,
`hari`, `akhir_pekan`, dan `dj_1jam_lalu`. Tanggal input hanya dipakai untuk
menurunkan `hari` dan `akhir_pekan`, bukan untuk melatih atau memengaruhi model
sebagai tanggal kalender. Split validasi mengikuti notebook: 80/20 atas jam
unik, stratified per akhir pekan, sehingga komposisi hari kerja dan akhir pekan
seimbang di latih dan uji. Empat model kandidat notebook (SARIMAX, SVR, Random
Forest, MLP) dilatih dan dituning 3-fold per arah; model dengan R² uji tertinggi
per arah dipakai untuk prediksi (saat ini Random Forest untuk Cawang dan MLP
untuk Slipi). Fitur kontinu `dj_1jam_lalu` diskalakan dengan `StandardScaler`
yang di-fit hanya pada data latih.

## Sumber data & aset

- Dataset: Google Drive `17PqAZQGPji5Qr81woETmZQ5kPO-vepCt` (observasi 29 Sep 2026 – 13 Dec 2026 WIB; 1.378 baris mentah → 1.146 baris bersih, 376 jam unik); rentang UI dibaca otomatis dari CSV.
- Cakupan jam tidak penuh 00–23; jam yang kosong ditampilkan pada tile **Jam tanpa data** di tab Jendela efektif dan tidak diimputasi.
- Foto latar: `static/pexels-photo-20530375.jpg` (aset yang disediakan pengguna).
- Font: Barlow & Barlow Condensed, di-self-host di `static/fonts/`.
