"""Dashboard Streamlit untuk prototipe DSS prediksi Derajat Kejenuhan (DJ).

Pipeline ini mengikuti notebook ``main (2).ipynb``:
normalisasi waktu -> cleansing -> grid per jam -> fitur lag 1 jam -> split
stratified 80/20 -> tuning Random Forest -> prediksi recursive.
"""

from __future__ import annotations

import io
import os
import warnings
from datetime import date, datetime, time, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
load_dotenv()


# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DSS Lalu Lintas | Prediksi DJ",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_FILE_ID = os.getenv("GOOGLE_DRIVE_FILE_ID", "").strip()
DEFAULT_URL = (
    f"https://drive.google.com/uc?export=download&id={DEFAULT_FILE_ID}"
    if DEFAULT_FILE_ID else ""
)
FEATURES = ["jam", "hari", "akhir_pekan", "dj_1jam_lalu"]
DIRECTIONS = ["Arah_Cawang", "Arah_Slipi"]
RF_SPACE = [
    {"max_depth": 4, "min_samples_leaf": 2},
    {"max_depth": 6, "min_samples_leaf": 2},
    {"max_depth": 8, "min_samples_leaf": 2},
    {"max_depth": 6, "min_samples_leaf": 5},
]


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --ink:#17212b; --muted:#667085; --blue:#1769aa; --mint:#dff7ef; --line:#e6ebf0; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color:var(--ink); }
    h1, h2, h3 { font-family:'Space Grotesk', sans-serif; letter-spacing:-.025em; }
    .block-container { max-width: 1440px; padding-top: 2.2rem; padding-bottom: 4rem; }
    /* Sidebar dihapus agar halaman fokus pada form prediksi utama. */
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display:none !important; }
    [data-testid="stAppViewContainer"] { margin-left:0 !important; }
    [data-testid="stMain"] { margin-left:0 !important; }
    .hero { background:linear-gradient(135deg,#102a43 0%,#1769aa 55%,#22a06b 140%); color:white; border-radius:24px; padding:34px 38px; margin-bottom:24px; box-shadow:0 18px 48px rgba(23,105,170,.18); }
    .hero h1 { color:white; font-size:clamp(2rem,4vw,3.45rem); margin:0 0 8px; }
    .hero p { color:#d9edf9; max-width:780px; font-size:1.05rem; margin:0; line-height:1.6; }
    .eyebrow { text-transform:uppercase; letter-spacing:.13em; font-size:.72rem; font-weight:700; color:#bdebd9; margin-bottom:10px; }
    .metric-card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:18px 20px; min-height:112px; box-shadow:0 5px 18px rgba(16,42,67,.04); }
    .metric-label { color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; font-weight:700; }
    .metric-value { font-family:'Space Grotesk'; font-size:1.75rem; font-weight:700; margin-top:7px; color:var(--ink); }
    .metric-note { color:var(--muted); font-size:.8rem; margin-top:4px; }
    .section-kicker { color:var(--blue); text-transform:uppercase; letter-spacing:.12em; font-size:.72rem; font-weight:700; margin:24px 0 5px; }
    .status { border-radius:14px; padding:18px 20px; color:white; }
    .status strong { display:block; font-family:'Space Grotesk'; font-size:1.65rem; margin-bottom:4px; }
    .status span { opacity:.92; font-size:.9rem; }
    .status-tidak-jenuh { background:#168b5b; } .status-jenuh { background:#b42318; }
    .info-box { background:#eef7ff; border:1px solid #c9e6fb; border-radius:14px; padding:15px 18px; color:#164b70; line-height:1.55; }
    .warning-box { background:#fff7e6; border:1px solid #ffdf9e; border-radius:14px; padding:15px 18px; color:#7a4d00; line-height:1.55; }
    div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:14px; padding:12px 16px; }
    .small-muted { color:var(--muted); font-size:.86rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data & model pipeline
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_csv(source: str, uploaded_bytes: bytes | None = None) -> pd.DataFrame:
    if uploaded_bytes is not None:
        return pd.read_csv(io.BytesIO(uploaded_bytes))
    return pd.read_csv(source)


@st.cache_data(show_spinner=False)
def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Preprocessing notebook, dengan sedikit validasi agar error mudah dibaca."""
    required = {
        "period_start", "period_end", "observed_seconds", "direction",
        "period_complete", "vehicles_total", "dj",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(sorted(missing)))

    df = raw.copy()
    df["period_start"] = pd.to_datetime(df["period_start"], utc=True).dt.tz_convert("Asia/Jakarta")
    df["period_end"] = pd.to_datetime(df["period_end"], utc=True).dt.tz_convert("Asia/Jakarta")

    complete = df["period_complete"].astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    df["period_complete"] = complete.fillna(False).astype(bool)

    numeric = [
        "observed_seconds", "vehicles_total", "observed_mp", "observed_bus",
        "observed_truck", "q_per_hour", "c_per_hour", "lanes", "lle_m",
        "c0_smp_per_lane", "fcle", "dj",
    ]
    for col in numeric:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    counts = {"raw": len(df)}
    df = df.loc[(df["period_complete"]) & (df["observed_seconds"] == 3600)].copy()
    counts["periode_lengkap"] = len(df)
    df = df.loc[(df["vehicles_total"] != 0) & df["dj"].notna()].copy()
    counts["target_valid"] = len(df)
    df["direction"] = df["direction"].replace(
        {"Arah_Kiri": "Arah_Cawang", "Arah_Kanan": "Arah_Slipi"}
    )
    df = df.drop_duplicates(subset=["period_start", "direction"], keep="first").copy()
    counts["setelah_deduplikasi"] = len(df)
    df["period_start"] = df["period_start"].dt.floor("h")
    df = df.sort_values(["direction", "period_start"]).reset_index(drop=True)

    # Buat grid satu jam dan fitur sesuai notebook. Celah sengaja tidak diimputasi.
    rows = []
    grids = {}
    for direction in DIRECTIONS:
        part = df[df["direction"] == direction].set_index("period_start").sort_index()
        if part.empty:
            continue
        idx = pd.date_range(part.index.min(), part.index.max(), freq="h", tz="Asia/Jakarta")
        series = part["dj"].reindex(idx)
        grids[direction] = series
        feat = pd.DataFrame(index=idx)
        feat["jam"] = idx.hour
        feat["hari"] = idx.dayofweek
        feat["akhir_pekan"] = (idx.dayofweek >= 5).astype(int)
        feat["dj_1jam_lalu"] = series.shift(1)
        feat["dj"] = series
        feat["direction"] = direction
        feat = feat.dropna(subset=["dj_1jam_lalu", "dj"])
        feat.index.name = "hour"
        rows.append(feat.reset_index())

    if not rows:
        raise ValueError("Tidak ada data valid untuk Arah_Cawang atau Arah_Slipi.")
    model_df = pd.concat(rows, ignore_index=True)
    model_df["hour_num"] = model_df["jam"]
    model_df["tanggal"] = model_df["hour"].dt.date
    counts["model_rows"] = len(model_df)
    counts["grid_gaps"] = int(sum(s.isna().sum() for s in grids.values()))
    return df, model_df, counts


def metric_row(y_true: np.ndarray, pred: np.ndarray) -> dict:
    y_true, pred = np.asarray(y_true, float), np.asarray(pred, float)
    nonzero = y_true != 0
    return {
        "R²": r2_score(y_true, pred),
        "MAE": mean_absolute_error(y_true, pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, pred)),
        "MAPE": np.mean(np.abs((y_true[nonzero] - pred[nonzero]) / y_true[nonzero])) * 100,
    }


def fit_rf(train_x: pd.DataFrame, train_y: pd.Series, cfg: dict) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
    ).fit(train_x[FEATURES], train_y)


def make_split(model_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique_hours = model_df.drop_duplicates("hour")[
        ["hour", "tanggal", "akhir_pekan"]
    ].sort_values("hour")
    test_hours: set[pd.Timestamp] = set()
    for weekend in sorted(unique_hours["akhir_pekan"].unique()):
        subset = unique_hours[unique_hours["akhir_pekan"] == weekend]
        n_test = int(round(len(subset) * 0.20))
        if n_test:
            test_hours.update(subset["hour"].iloc[-n_test:].tolist())
    train = model_df[~model_df["hour"].isin(test_hours)].copy().reset_index(drop=True)
    test = model_df[model_df["hour"].isin(test_hours)].copy().reset_index(drop=True)
    return train, test


def tune_rf(direction_train: pd.DataFrame) -> dict:
    """Tuning ringan 3-fold expanding window, sama seperti ruang RF notebook."""
    d = direction_train.sort_values("hour").reset_index(drop=True)
    n = len(d)
    folds = [(int(.57 * n), int(.71 * n)), (int(.71 * n), int(.85 * n)), (int(.85 * n), n)]
    scores = []
    for cfg in RF_SPACE:
        fold_scores = []
        for start, end in folds:
            model = fit_rf(d.iloc[:start], d.iloc[:start]["dj"], cfg)
            pred = model.predict(d.iloc[start:end][FEATURES])
            actual = d.iloc[start:end]["dj"].to_numpy(float)
            nonzero = actual != 0
            fold_scores.append(float(np.mean(np.abs((actual[nonzero] - pred[nonzero]) / actual[nonzero])) * 100))
        scores.append(float(np.mean(fold_scores)))
    return RF_SPACE[int(np.argmin(scores))]


@st.cache_resource(show_spinner=False)
def train_bundle(model_df: pd.DataFrame) -> dict:
    train, test = make_split(model_df)
    models, configs, metrics, predictions = {}, {}, [], {}
    for direction in DIRECTIONS:
        tr = train[train["direction"] == direction].sort_values("hour").reset_index(drop=True)
        te = test[test["direction"] == direction].sort_values("hour").reset_index(drop=True)
        if tr.empty:
            continue
        cfg = tune_rf(tr)
        model = fit_rf(tr, tr["dj"], cfg)
        configs[direction] = cfg
        models[direction] = model

        baseline_profile = tr.groupby("hour_num")["dj"].mean()
        baseline_train = tr["hour_num"].map(baseline_profile).fillna(tr["dj"].mean()).to_numpy()
        baseline_test = te["hour_num"].map(baseline_profile).fillna(tr["dj"].mean()).to_numpy()
        rf_train = model.predict(tr[FEATURES])
        rf_test = model.predict(te[FEATURES]) if not te.empty else np.array([])
        predictions[(direction, "Baseline", "train")] = baseline_train
        predictions[(direction, "Baseline", "test")] = baseline_test
        predictions[(direction, "RandomForest", "train")] = rf_train
        predictions[(direction, "RandomForest", "test")] = rf_test
        for name, actual, pred, part in [
            ("Baseline", tr["dj"], baseline_train, "Latih"),
            ("RandomForest", tr["dj"], rf_train, "Latih"),
            ("Baseline", te["dj"], baseline_test, "Uji"),
            ("RandomForest", te["dj"], rf_test, "Uji"),
        ]:
            if len(actual):
                metrics.append({"Arah": direction, "Model": name, "Data": part, **metric_row(actual, pred)})

    # Model final untuk DSS dilatih ulang memakai semua data valid per arah.
    full_models = {}
    for direction in DIRECTIONS:
        all_d = model_df[model_df["direction"] == direction].sort_values("hour").reset_index(drop=True)
        if not all_d.empty:
            full_models[direction] = fit_rf(all_d, all_d["dj"], configs.get(direction, RF_SPACE[1]))
    return {
        "train": train, "test": test, "models": models, "full_models": full_models,
        "configs": configs, "metrics": pd.DataFrame(metrics), "predictions": predictions,
    }


def classify(dj: float) -> str:
    """Klasifikasi PKJI sederhana: DJ >= 0,85 jenuh, selain itu tidak jenuh."""
    return "Jenuh" if dj >= 0.85 else "Tidak Jenuh"


def recursive_forecast(bundle: dict, model_df: pd.DataFrame, direction: str, start: pd.Timestamp, horizon: int) -> pd.DataFrame:
    model = bundle["full_models"][direction]
    hist = model_df[model_df["direction"] == direction].set_index("hour")["dj"].sort_index().copy()
    current = start
    output = []
    for _ in range(horizon):
        previous = current - pd.Timedelta(hours=1)
        lag = hist.get(previous, np.nan)
        if pd.isna(lag):
            # Tidak mengimputasi data training; untuk prakiraan multi-step,
            # gunakan prediksi sebelumnya bila tersedia.
            lag = output[-1]["dj_prediksi"] if output else float(hist.dropna().iloc[-1])
        x = pd.DataFrame([{
            "jam": current.hour,
            "hari": current.dayofweek,
            "akhir_pekan": int(current.dayofweek >= 5),
            "dj_1jam_lalu": float(lag),
        }])
        pred = float(np.clip(model.predict(x[FEATURES])[0], 0, 1))
        output.append({"Waktu": current, "dj_prediksi": pred, "Status": classify(pred), "DJ_lag": float(lag)})
        hist.loc[current] = pred
        current += pd.Timedelta(hours=1)
    return pd.DataFrame(output)


# ---------------------------------------------------------------------------
# Komponen UI
# ---------------------------------------------------------------------------
def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def plot_theme(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.22)
    ax.set_facecolor("#ffffff")
    ax.figure.set_facecolor("#ffffff")


def show_status(dj: float, prefix: str = "Status prediksi") -> None:
    status = classify(dj)
    status_class = status.lower().replace(" ", "-")
    st.markdown(
        f'<div class="status status-{status_class}"><strong>{prefix}: {status}</strong>'
        f'<span>Derajat Kejenuhan (DJ) = {dj:.3f} · DJ ≥ 0,85 = Jenuh</span></div>',
        unsafe_allow_html=True,
    )


def main():
    st.markdown(
        '<div class="hero"><div class="eyebrow">Decision support system · PKJI 2023</div>'
        '<h1>Prediksi arus lalu lintas per jam</h1>'
        '<p>Ubah riwayat Derajat Kejenuhan menjadi peringatan dini untuk arah Cawang dan Slipi. '
        'Model mempelajari pola jam, hari, akhir pekan, serta DJ satu jam sebelumnya.</p></div>',
        unsafe_allow_html=True,
    )

    # Form utama ditampilkan sebelum proses training agar halaman langsung
    # siap diisi dan tidak berhenti pada layar loading.
    st.markdown('<div class="section-kicker">Input prediksi</div>', unsafe_allow_html=True)
    st.subheader("Masukkan fitur lalu prediksi kondisi lalu lintas")
    st.caption("Isi fitur berikut, lalu tekan tombol Prediksi DJ. Dataset dan model dimuat otomatis di belakang layar.")
    day_options_main = {
        "Senin": 0, "Selasa": 1, "Rabu": 2, "Kamis": 3,
        "Jumat": 4, "Sabtu": 5, "Minggu": 6,
    }
    with st.form("main_prediction_form", clear_on_submit=False):
        main_c1, main_c2, main_c3, main_c4 = st.columns(4)
        with main_c1:
            main_direction = st.selectbox("Arah lalu lintas", DIRECTIONS)
        with main_c2:
            main_hour = st.number_input("Jam prediksi (0–23 WIB)", min_value=0, max_value=23, value=8, step=1)
        with main_c3:
            main_day_name = st.selectbox("Hari prediksi", list(day_options_main))
        with main_c4:
            main_lag = st.number_input(
                "DJ satu jam sebelumnya", min_value=0.0, max_value=1.0,
                value=0.500, step=0.001, format="%.3f",
                help="Nilai DJ aktual pada satu jam sebelum waktu prediksi.",
            )
        st.caption("DJ ≥ 0,85 = Jenuh · DJ < 0,85 = Tidak Jenuh/Lengang")
        main_submit = st.form_submit_button("🚦 Prediksi DJ", type="primary", use_container_width=True)

    # Jangan memuat dataset/model sebelum pengguna meminta prediksi.
    if not main_submit:
        st.info("Silakan isi kolom di atas, lalu tekan tombol **Prediksi DJ**.")
        return

    try:
        # Dataset default digunakan untuk melatih model. Pengguna tidak perlu
        # melakukan browse/upload file untuk memakai form prediksi manual.
        if not DEFAULT_URL:
            raise RuntimeError(
                "GOOGLE_DRIVE_FILE_ID belum diatur. Buat file .env dan isi "
                "GOOGLE_DRIVE_FILE_ID dengan ID file Google Drive dataset."
            )
        raw = load_csv(DEFAULT_URL)
        clean, model_df, counts = preprocess(raw)
    except Exception as exc:
        st.error(f"Data belum dapat diproses: {exc}")
        st.info("Pastikan CSV memiliki kolom period_start, period_end, direction, period_complete, vehicles_total, dan dj.")
        st.stop()

    with st.spinner("Menyiapkan data dan melatih model per arah…"):
        bundle = train_bundle(model_df)

    main_day = day_options_main[main_day_name]
    main_features = pd.DataFrame([{
        "jam": int(main_hour),
        "hari": int(main_day),
        "akhir_pekan": int(main_day >= 5),
        "dj_1jam_lalu": float(main_lag),
    }])
    main_prediction = float(np.clip(
        bundle["full_models"][main_direction].predict(main_features[FEATURES])[0], 0, 1
    ))
    main_status = classify(main_prediction)
    st.markdown("### Hasil prediksi")
    result_left, result_right = st.columns([1, 2])
    with result_left:
        metric_card("DJ prediksi", f"{main_prediction:.3f}", main_status)
    with result_right:
        show_status(main_prediction, main_direction)
    st.success(
        f"{main_direction} pada hari {main_day_name}, jam {int(main_hour):02d}:00 WIB "
        f"diprediksi memiliki DJ **{main_prediction:.3f}** dan terindikasi **{main_status}**."
    )

    # Mode aplikasi utama memang hanya input -> hasil. Dashboard EDA, data
    # mentah, dan tabel pipeline tidak ditampilkan kepada pengguna.
    return

    latest = clean["period_start"].max()
    mean_dj = clean["dj"].mean()
    latest_by_direction = (
        clean.sort_values("period_start").groupby("direction", as_index=False).tail(1)
        .set_index("direction")["dj"].to_dict()
    )
    tabs = st.tabs(["Ringkasan", "Prediksi DSS", "Evaluasi model", "EDA", "Data & pipeline"])

    with tabs[0]:
        st.markdown('<div class="section-kicker">Ikhtisar data</div>', unsafe_allow_html=True)
        cols = st.columns(4)
        with cols[0]: metric_card("Data mentah", f"{len(raw):,}", "baris dari CSV")
        with cols[1]: metric_card("Data model", f"{len(model_df):,}", "setelah grid & lag")
        with cols[2]: metric_card("Rata-rata DJ", f"{mean_dj:.3f}", "seluruh arah")
        with cols[3]: metric_card("Data terakhir", latest.strftime("%d %b %Y"), latest.strftime("%H:%M WIB"))

        st.markdown('<div class="section-kicker">Kondisi terbaru per arah</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        for col, direction in zip([c1, c2], DIRECTIONS):
            with col:
                value = latest_by_direction.get(direction)
                if value is None:
                    st.warning(f"Tidak ada data {direction}.")
                else:
                    show_status(float(value), direction)

        st.markdown('<div class="section-kicker">Pola DJ per jam</div>', unsafe_allow_html=True)
        hourly = clean.assign(jam=clean["period_start"].dt.hour).groupby("jam")["dj"].mean()
        fig, ax = plt.subplots(figsize=(12, 3.7))
        ax.plot(hourly.index, hourly.values, marker="o", color="#1769aa", linewidth=2.5)
        ax.axhline(.85, color="#de350b", linestyle="--", linewidth=1.2, label="Ambang macet 0,85")
        ax.fill_between(hourly.index, hourly.values, .85, where=hourly.values >= .85, color="#de350b", alpha=.12)
        ax.set(xlabel="Jam (WIB)", ylabel="Rata-rata DJ", xticks=range(24), ylim=(0, max(1, hourly.max() * 1.12)))
        ax.legend(frameon=False, loc="upper left")
        plot_theme(ax)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with tabs[1]:
        st.markdown('<div class="section-kicker">Peringatan dini lanjutan</div>', unsafe_allow_html=True)
        st.subheader("Forecast DJ beberapa jam ke depan")
        st.caption("Prediksi bersifat recursive: hasil pada satu jam menjadi fitur lag untuk jam berikutnya.")
        left, right = st.columns([1, 1])
        with left:
            direction = st.selectbox("Arah lalu lintas", [d for d in DIRECTIONS if d in bundle["full_models"]])
            horizon = st.slider("Horizon prediksi (jam)", 1, 24, 6)
        default_start = (latest + pd.Timedelta(hours=1)).to_pydatetime()
        with right:
            pred_date = st.date_input("Tanggal mulai", value=default_start.date())
            pred_time = st.time_input("Jam mulai (WIB)", value=default_start.time().replace(tzinfo=None))
        start = pd.Timestamp(datetime.combine(pred_date, pred_time), tz="Asia/Jakarta")
        if start <= latest:
            st.warning("Waktu mulai berada di dalam periode historis. Untuk DSS, gunakan waktu setelah data terakhir.")
        forecast = recursive_forecast(bundle, model_df, direction, start, horizon)
        peak = forecast.loc[forecast["dj_prediksi"].idxmax()]
        cols = st.columns(4)
        with cols[0]: metric_card("DJ jam pertama", f"{forecast.iloc[0].dj_prediksi:.3f}", forecast.iloc[0].Status)
        with cols[1]: metric_card("DJ tertinggi", f"{peak.dj_prediksi:.3f}", peak.Waktu.strftime("%d %b · %H:%M"))
        with cols[2]: metric_card("Jam jenuh", str(int((forecast.dj_prediksi >= .85).sum())), f"dari {horizon} jam")
        with cols[3]: metric_card("Model", "Random Forest", f"depth {bundle['configs'][direction]['max_depth']}")

        show_status(float(forecast.iloc[0].dj_prediksi), f"{direction} · {forecast.iloc[0].Waktu.strftime('%d %b %H:%M')}")
        st.markdown("#### Grafik prakiraan")
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(forecast["Waktu"], forecast["dj_prediksi"], marker="o", linewidth=2.6, color="#1769aa")
        ax.axhline(.85, color="#de350b", linestyle="--", label="Ambang jenuh 0,85")
        ax.set_ylim(0, max(.95, forecast.dj_prediksi.max() * 1.18))
        ax.set_ylabel("DJ prediksi"); ax.set_xlabel("Waktu (WIB)")
        ax.legend(frameon=False, ncol=2); plot_theme(ax)
        fig.autofmt_xdate()
        st.pyplot(fig, use_container_width=True); plt.close(fig)
        table = forecast.copy()
        table["Waktu"] = table["Waktu"].dt.strftime("%d-%m-%Y %H:%M")
        table["dj_prediksi"] = table["dj_prediksi"].round(4)
        table["DJ_lag"] = table["DJ_lag"].round(4)
        st.dataframe(table.rename(columns={"Waktu": "Waktu (WIB)", "dj_prediksi": "DJ prediksi", "DJ_lag": "DJ satu jam lalu"}), use_container_width=True, hide_index=True)

    with tabs[2]:
        st.markdown('<div class="section-kicker">Validasi holdout</div>', unsafe_allow_html=True)
        st.subheader("Kinerja Random Forest terhadap baseline")
        st.caption("Split mengikuti notebook: 80/20 stratified berdasarkan akhir pekan, dihitung per jam unik.")
        metrics = bundle["metrics"].copy()
        metrics_display = metrics.copy()
        for col in ["R²", "MAE", "RMSE"]: metrics_display[col] = metrics_display[col].map(lambda x: f"{x:.4f}")
        metrics_display["MAPE"] = metrics_display["MAPE"].map(lambda x: f"{x:.2f}%")
        st.dataframe(metrics_display, use_container_width=True, hide_index=True)
        st.markdown("#### Aktual vs prediksi pada data uji")
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
        for ax, direction in zip(axes, DIRECTIONS):
            test_d = bundle["test"][bundle["test"]["direction"] == direction].sort_values("hour")
            pred = bundle["predictions"].get((direction, "RandomForest", "test"), np.array([]))
            if test_d.empty: continue
            ax.plot(test_d["hour"], test_d["dj"], color="#17212b", marker="o", ms=3, label="Aktual")
            ax.plot(test_d["hour"], pred, color="#1769aa", linewidth=2, label="Random Forest")
            ax.axhline(.85, color="#de350b", linestyle=":", label="Ambang 0,85")
            ax.set_title(direction); ax.set_ylabel("DJ"); ax.legend(frameon=False, ncol=3); plot_theme(ax)
        axes[-1].set_xlabel("Waktu (WIB)")
        fig.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)

        st.markdown('<div class="info-box">R², MAE, dan RMSE digunakan bersama untuk membaca kualitas model. MAPE ditampilkan sebagai pelengkap karena dapat membesar pada DJ yang sangat rendah.</div>', unsafe_allow_html=True)

    with tabs[3]:
        st.markdown('<div class="section-kicker">Exploratory data analysis</div>', unsafe_allow_html=True)
        st.subheader("Mengenali pola lalu lintas")
        e1, e2 = st.columns(2)
        with e1:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(clean["dj"], bins=20, color="#1769aa", edgecolor="white")
            ax.axvline(.85, color="#de350b", linestyle="--", label="Ambang 0,85")
            ax.set(xlabel="DJ", ylabel="Frekuensi", title="Distribusi Derajat Kejenuhan"); ax.legend(frameon=False); plot_theme(ax)
            st.pyplot(fig, use_container_width=True); plt.close(fig)
        with e2:
            by_direction = clean.groupby("direction")["dj"].mean().sort_values()
            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.bar(by_direction.index, by_direction.values, color=["#22a06b", "#1769aa"])
            ax.axhline(.85, color="#de350b", linestyle="--", label="Ambang 0,85")
            ax.set_ylim(0, 1); ax.set_ylabel("Rata-rata DJ"); ax.set_title("Rata-rata DJ per Arah"); plot_theme(ax)
            for bar in bars: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.025, f"{bar.get_height():.3f}", ha="center")
            st.pyplot(fig, use_container_width=True); plt.close(fig)
        st.markdown("#### Volume kendaraan menurut jam")
        vehicle_cols = [c for c in ["observed_mp", "observed_bus", "observed_truck"] if c in clean]
        if vehicle_cols:
            hourly_vehicle = clean.assign(jam=clean.period_start.dt.hour).groupby("jam")[vehicle_cols].mean()
            st.line_chart(hourly_vehicle, height=330)
        st.markdown("#### Rata-rata DJ menurut hari")
        day_names = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
        day = clean.assign(hari=clean.period_start.dt.dayofweek).groupby("hari")["dj"].mean()
        st.bar_chart(pd.Series(day.values, index=[day_names[i] for i in day.index]), height=260)

    with tabs[4]:
        st.markdown('<div class="section-kicker">Transparansi pipeline</div>', unsafe_allow_html=True)
        st.subheader("Data yang dipakai aplikasi")
        c1, c2, c3 = st.columns(3)
        with c1: metric_card("Baris mentah", f"{counts['raw']:,}", "sebelum cleansing")
        with c2: metric_card("Baris valid", f"{counts['setelah_deduplikasi']:,}", "setelah filter & deduplikasi")
        with c3: metric_card("Baris fitur", f"{counts['model_rows']:,}", "target dan lag tersedia")
        st.markdown("#### Tahapan preprocessing")
        steps = pd.DataFrame({"Tahap": ["Data mentah", "Periode lengkap 3600 detik", "vehicles_total ≠ 0 & dj valid", "Deduplikasi per waktu-arah", "Grid jam + lag 1 jam"], "Baris": [counts["raw"], counts["periode_lengkap"], counts["target_valid"], counts["setelah_deduplikasi"], counts["model_rows"]]})
        st.dataframe(steps, hide_index=True, use_container_width=True)
        st.markdown("#### Sampel data bersih")
        st.dataframe(clean.head(20), use_container_width=True, hide_index=True)
        st.markdown('<div class="warning-box"><b>Catatan deployment:</b> aplikasi memprediksi DJ, bukan volume kendaraan. Kolom q_per_hour, c_per_hour, dan volume kendaraan tidak dipakai sebagai fitur prediksi agar tidak terjadi leakage karena merupakan turunan dari target atau arus pada jam yang sama.</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
