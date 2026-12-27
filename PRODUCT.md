# PRODUCT — DSS Prediksi Arus Lalu Lintas

## What it is
Streamlit decision-support tool that predicts hourly traffic saturation (Derajat Kejenuhan, DJ) for two Jakarta corridor directions, `Arah_Cawang` and `Arah_Slipi`, from a Google Drive CSV dataset. Built from notebook `main (2).ipynb`.

## Users & scene
Traffic planners / students evaluating congestion risk at a desk, late evening, in dim ambient light (matches the night-corridor dataset and the supplied street photograph). They need a fast read of risk plus the evidence behind it, not a data dump.

## Truth
- Saturation threshold: DJ >= 0.85 = Jenuh, below = Tidak Jenuh/Lengang (PKJI 2023).
- Features: `jam`, `hari`, `akhir_pekan`, `dj_1jam_lalu`. Tanggal Historis
  dibatasi pada rentang dataset dan Tanggal Prediksi wajib berada setelahnya;
  tanggal otomatis menentukan hari dan akhir pekan untuk konteks UI, tetapi
  tidak menjadi fitur model. Random Forest regressor per direction.
- Data source: local `data/dummy_agregat_sep_des.csv`, with the available date range read dynamically after preprocessing.
- Findings from the dataset: weekday midday (10:00-14:00) is the dominant Jenuh window, Arah_Slipi peaks at 14:00, weekend risk shifts to morning (08:00-12:00) for Cawang and afternoon (15:00-16:00) for Slipi; nighttime after 18:00 is consistently low/empty.
- Model is trained live from the Drive CSV; metrics are computed on a chronological 80/20 holdout per direction so the dashboard never prints unverified numbers.

## Constraints
- Single Streamlit app, no extra services; dataset stays remote and auto-loaded.
- No raw data tables exposed in the main prediction flow.
- Indonesian copy.
