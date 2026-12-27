# DSS Prediksi Arus Lalu Lintas

Aplikasi Streamlit dari notebook `main (2).ipynb` untuk memprediksi **Derajat
Kejenuhan (DJ)** per jam pada arah `Arah_Cawang` dan `Arah_Slipi`.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Sebelum menjalankan aplikasi, buat file `.env` di folder project dengan isi:

```env
GOOGLE_DRIVE_FILE_ID=ID_FILE_GOOGLE_DRIVE_ANDA
```

Contoh format tersedia pada `.env.example`. File `.env` sudah masuk ke
`.gitignore`, sehingga tidak ikut ter-upload ke GitHub.

Aplikasi otomatis mengambil dataset dari Google Drive yang dipakai notebook.
Pengguna tidak perlu melakukan browse/upload file. Setelah aplikasi terbuka,
langsung gunakan form input pada halaman utama. Aplikasi hanya menampilkan
form input dan hasil prediksi, bukan data mentah atau tabel dataset.

## Isi aplikasi

- **Input prediksi**: arah, jam, hari, dan DJ satu jam sebelumnya.
- **Hasil prediksi**: nilai DJ dan indikasi **Jenuh** atau **Tidak Jenuh/Lengang**.

## Catatan metodologi

Preprocessing mengikuti notebook: waktu dinormalisasi ke `Asia/Jakarta`, hanya
periode lengkap 3.600 detik yang dipakai, data dideduplikasi per waktu-arah,
kemudian dibuat grid jam penuh tanpa imputasi celah. Fitur model adalah `jam`,
`hari`, `akhir_pekan`, dan `dj_1jam_lalu`. Random Forest dipakai sebagai model
deployment karena menjadi model terpilih di notebook untuk kedua arah.
