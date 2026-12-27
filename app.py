"""DSS Prediksi Arus Lalu Lintas — Streamlit.

Night Corridor instrument console: prediksi Derajat Kejenuhan (DJ) per jam
untuk Arah_Cawang dan Arah_Slipi, plus dashboard statistik yang menjawab
pertanyaan "kemacetan efektif terjadi pada hari dan jam kapan".
"""

from __future__ import annotations

import io
import os
import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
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
    initial_sidebar_state="collapsed",
)

DEFAULT_FILE_ID = os.getenv("GOOGLE_DRIVE_FILE_ID", "").strip()
DEFAULT_URL = (
    f"https://drive.google.com/uc?export=download&id={DEFAULT_FILE_ID}"
    if DEFAULT_FILE_ID
    else ""
)
LOCAL_DATASET = os.path.join(
    os.path.dirname(__file__), "data", "dummy_agregat_sep_des.csv"
)
DATA_SOURCE = os.getenv("DATASET_PATH", LOCAL_DATASET).strip()
FEATURES = ["jam", "hari", "akhir_pekan", "dj_1jam_lalu"]
DIRECTIONS = ["Arah_Cawang", "Arah_Slipi"]
DAY_NAMES = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
DAY_SHORT = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
# Hari libur nasional tetap yang berada di sekitar periode dataset.
HOLIDAYS = {
    date(2026, 12, 25): "Hari Natal",
    date(2027, 1, 1): "Tahun Baru Masehi",
}
RF_SPACE = [
    {"max_depth": 4, "min_samples_leaf": 2},
    {"max_depth": 6, "min_samples_leaf": 2},
    {"max_depth": 8, "min_samples_leaf": 2},
    {"max_depth": 6, "min_samples_leaf": 5},
]
THRESHOLD = 0.85

# Palet Night Corridor
INK = "#eef2f6"
MUTED = "#91a0ae"
AMBER = "#ffc247"
MINT = "#3ddc97"
ROSE = "#ff5a5f"
LINE = "rgba(255,255,255,0.09)"
PANEL = "rgba(8,13,18,0.72)"


# ---------------------------------------------------------------------------
# Gaya
# ---------------------------------------------------------------------------
CSS = """
<style>
@font-face { font-family:'Barlow'; font-weight:400; font-display:swap;
  src:url('app/static/fonts/barlow-400.woff2') format('woff2'); }
@font-face { font-family:'Barlow'; font-weight:500; font-display:swap;
  src:url('app/static/fonts/barlow-500.woff2') format('woff2'); }
@font-face { font-family:'Barlow'; font-weight:600; font-display:swap;
  src:url('app/static/fonts/barlow-600.woff2') format('woff2'); }
@font-face { font-family:'Barlow'; font-weight:700; font-display:swap;
  src:url('app/static/fonts/barlow-700.woff2') format('woff2'); }
@font-face { font-family:'Barlow Condensed'; font-weight:600; font-display:swap;
  src:url('app/static/fonts/barlow-condensed-600.woff2') format('woff2'); }
@font-face { font-family:'Barlow Condensed'; font-weight:700; font-display:swap;
  src:url('app/static/fonts/barlow-condensed-700.woff2') format('woff2'); }

:root{
  --ink:#eef2f6; --muted:#91a0ae; --amber:#ffc247; --mint:#3ddc97; --rose:#ff5a5f;
  --line:rgba(255,255,255,.09); --panel:rgba(8,13,18,.72); --panel-2:rgba(10,16,22,.86);
}
html, body, [class*="css"]{ font-family:'Barlow',sans-serif; color:var(--ink); }
h1,h2,h3,h4{ font-family:'Barlow Condensed',sans-serif; letter-spacing:-.01em; }

/* Background foto koridor + scrim */
.stApp{
  background:
    linear-gradient(90deg, rgba(4,8,12,.88) 0%, rgba(4,8,12,.68) 40%, rgba(4,8,12,.42) 100%),
    linear-gradient(180deg, rgba(4,8,12,.10) 0%, rgba(4,8,12,.45) 55%, rgba(4,8,12,.78) 100%),
    url('app/static/pexels-photo-20530375.jpg') center 34% / cover fixed no-repeat;
  background-color:#060a0e;
}
header[data-testid="stHeader"]{ background:transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], .stAppDeployButton{ display:none !important; }
[data-testid="stAppViewContainer"] > section:first-child{ padding-top:0 !important; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"]{ display:none !important; }
[data-testid="stAppViewContainer"]{ margin-left:0 !important; }
[data-testid="stMain"]{ margin-left:0 !important; }
.block-container{ max-width:1480px; padding-top:1.4rem; padding-bottom:4rem; }

/* Top bar */
.corridor-bar{ display:flex; align-items:center; justify-content:space-between;
  gap:18px; padding:12px 20px; margin-bottom:18px;
  background:var(--panel); border:1px solid var(--line); border-radius:16px;
  backdrop-filter:blur(14px); box-shadow:0 18px 44px rgba(0,0,0,.35); }
.brand{ display:flex; align-items:center; gap:12px; }
.brand-mark{ width:34px; height:34px; border-radius:10px; background:var(--amber);
  display:grid; place-items:center; color:#0a0f14; font:700 1.15rem 'Barlow Condensed'; }
.brand-name{ font:600 1.02rem 'Barlow'; line-height:1.15; }
.brand-sub{ font:500 .74rem 'Barlow'; color:var(--muted); letter-spacing:.04em; }
.bar-chip{ font:600 .76rem 'Barlow'; color:var(--ink); padding:7px 12px;
  border:1px solid var(--line); border-radius:999px; background:rgba(255,255,255,.04); }
.bar-legend{ display:flex; gap:14px; align-items:center; font:500 .78rem 'Barlow'; color:var(--muted); }
.dot{ width:9px; height:9px; border-radius:50%; display:inline-block; margin-right:6px; }

/* Rail kiri */
.rail-head{ display:flex; align-items:baseline; justify-content:space-between; margin-bottom:2px; }
.rail-title{ font:700 2rem/1 'Barlow Condensed'; }
.rail-note{ font:500 .82rem 'Barlow'; color:var(--muted); line-height:1.5; margin-top:6px; }

div[data-testid="stForm"]{
  background:var(--panel); border:1px solid var(--line); border-radius:18px;
  padding:18px 18px 14px; backdrop-filter:blur(14px);
  box-shadow:0 22px 50px rgba(0,0,0,.35);
}
[data-testid="stWidgetLabel"] p{ font:600 .78rem 'Barlow' !important; color:var(--muted) !important;
  letter-spacing:.02em; }
[data-baseweb="select"] > div, .stNumberInput [data-baseweb="input"],
.stDateInput [data-baseweb="input"]{
  background:rgba(255,255,255,.05) !important; border:1px solid var(--line) !important;
  border-radius:10px !important; color:var(--ink) !important; min-height:42px;
}
[data-baseweb="select"] * , .stNumberInput input{ color:var(--ink) !important; font:500 .95rem 'Barlow' !important; }
.stNumberInput button{ background:rgba(255,255,255,.05) !important; border:0 !important; color:var(--ink) !important; }
[data-testid="stFormSubmitButton"] button, .stButton button{
  background:var(--amber) !important; color:#0a0f14 !important; border:0 !important;
  border-radius:10px !important; font:700 1rem 'Barlow' !important; min-height:46px;
  box-shadow:0 10px 26px rgba(255,194,71,.22);
}
[data-testid="stFormSubmitButton"] button:hover, .stButton button:hover{
  background:#ffd166 !important; transform:translateY(-1px); }
.stSlider [data-baseweb="slider"] div[role="slider"]{ background:var(--amber) !important; }

/* Panel hasil */
.result{ border-radius:18px; padding:18px 18px 16px; margin-top:14px;
  background:var(--panel-2); border:1px solid var(--line); }
.result-head{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; }
.result-label{ font:600 .74rem 'Barlow'; color:var(--muted); text-transform:uppercase; letter-spacing:.09em; }
.result-value{ font:700 3.6rem/1 'Barlow Condensed'; margin-top:2px; letter-spacing:-.02em; }
.result-sub{ font:500 .86rem 'Barlow'; color:var(--muted); margin-top:2px; }
.pill{ font:700 .78rem 'Barlow'; padding:7px 12px; border-radius:999px; white-space:nowrap; }
.pill-safe{ background:rgba(61,220,151,.14); color:var(--mint); border:1px solid rgba(61,220,151,.35); }
.pill-jenuh{ background:rgba(255,90,95,.16); color:var(--rose); border:1px solid rgba(255,90,95,.42); }
.gauge{ margin-top:14px; }
.gauge-track{ position:relative; height:9px; border-radius:999px;
  background:linear-gradient(90deg, rgba(61,220,151,.35) 0%, rgba(255,194,71,.35) 70%, rgba(255,90,95,.5) 85%, rgba(255,90,95,.8) 100%); }
.gauge-marker{ position:absolute; top:50%; width:4px; height:18px; border-radius:2px;
  background:var(--ink); transform:translate(-50%,-50%); box-shadow:0 0 0 2px rgba(6,10,14,.9); }
.gauge-scale{ display:flex; justify-content:space-between; font:500 .72rem 'Barlow';
  color:var(--muted); margin-top:6px; }
.result-sentence{ font:500 .88rem/1.5 'Barlow'; margin-top:12px; color:var(--ink); }
.result-sentence b{ color:var(--amber); }

/* Header statistik */
.dash-head{ display:flex; align-items:flex-end; justify-content:space-between; gap:16px; margin-bottom:10px; }
.dash-title{ font:700 2.5rem/1.02 'Barlow Condensed'; margin:0; }
.dash-caption{ font:500 .92rem/1.55 'Barlow'; color:var(--muted); max-width:68ch; margin:8px 0 0; }

/* Stat tiles */
.tiles{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:14px 0 16px; }
.tile{ background:var(--panel); border:1px solid var(--line); border-radius:14px;
  padding:14px 15px; backdrop-filter:blur(12px); }
.tile-label{ font:600 .72rem 'Barlow'; letter-spacing:.07em; text-transform:uppercase; color:var(--muted); }
.tile-value{ font:700 1.95rem/1.05 'Barlow Condensed'; margin-top:6px; }
.tile-note{ font:500 .78rem 'Barlow'; color:var(--muted); margin-top:3px; line-height:1.35; }

/* Panel grafik */
[data-testid="stPlotlyChart"]{
  background:var(--panel); border:1px solid var(--line); border-radius:16px;
  padding:10px 12px 6px; backdrop-filter:blur(12px);
}
[data-testid="stTabs"] [data-baseweb="tab-list"]{ gap:6px; border-bottom:1px solid var(--line); }
[data-testid="stTabs"] [data-baseweb="tab"]{ font:600 .9rem 'Barlow'; color:var(--muted);
  background:transparent; padding:9px 14px; border-radius:10px 10px 0 0; }
[data-testid="stTabs"] [aria-selected="true"]{ color:var(--ink) !important; background:rgba(255,255,255,.05); }
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{ background:var(--amber) !important; }
.detail-box{ background:var(--panel); border:1px solid var(--line); border-radius:16px;
  padding:16px 18px; margin-top:12px; }
.detail-box h4{ font:700 1.25rem/1.1 'Barlow Condensed'; margin:0 0 6px; }
.detail-box p, .detail-box li{ font:500 .88rem/1.55 'Barlow'; color:var(--ink); }
.detail-box .muted{ color:var(--muted); }
.seg{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; }
.seg-card{ background:rgba(255,255,255,.035); border:1px solid var(--line); border-radius:12px; padding:13px 14px; }
.seg-card .k{ font:600 .72rem 'Barlow'; text-transform:uppercase; letter-spacing:.07em; color:var(--muted); }
.seg-card .v{ font:700 1.55rem/1.1 'Barlow Condensed'; margin-top:4px; }
.seg-card .m{ font:500 .8rem 'Barlow'; color:var(--muted); margin-top:4px; line-height:1.4; }
.small-note{ font:500 .78rem 'Barlow'; color:var(--muted); margin-top:8px; line-height:1.45; }

div[data-testid="stDataFrame"]{ background:var(--panel); border:1px solid var(--line); border-radius:14px; }
.stAlert{ background:var(--panel-2) !important; border:1px solid var(--line) !important;
  color:var(--ink) !important; border-radius:12px !important; }
.stSpinner > div{ border-top-color:var(--amber) !important; }

::selection{ background:rgba(255,194,71,.35); color:#fff; }
*:focus-visible{ outline:2px solid var(--amber) !important; outline-offset:2px; }
::-webkit-scrollbar{ width:10px; height:10px; }
::-webkit-scrollbar-track{ background:#060a0e; }
::-webkit-scrollbar-thumb{ background:rgba(255,255,255,.16); border-radius:999px; border:2px solid #060a0e; }

@media (max-width: 900px){
  .tiles{ grid-template-columns:repeat(2,minmax(0,1fr)); }
  .corridor-bar{ flex-wrap:wrap; }
  .dash-title{ font-size:2rem; }
  .rail-title{ font-size:1.6rem; }
  .result-value{ font-size:3rem; }
  .seg{ grid-template-columns:1fr; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data & model pipeline
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_csv(source: str) -> pd.DataFrame:
    return pd.read_csv(source)


@st.cache_data(show_spinner=False)
def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Preprocessing notebook, dengan validasi agar error mudah dibaca."""
    required = {
        "period_start",
        "period_end",
        "observed_seconds",
        "direction",
        "period_complete",
        "vehicles_total",
        "dj",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(sorted(missing)))

    df = raw.copy()
    df["period_start"] = pd.to_datetime(df["period_start"], utc=True).dt.tz_convert(
        "Asia/Jakarta"
    )
    df["period_end"] = pd.to_datetime(df["period_end"], utc=True).dt.tz_convert(
        "Asia/Jakarta"
    )

    complete = (
        df["period_complete"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )
    df["period_complete"] = complete.fillna(False).astype(bool)

    numeric = [
        "observed_seconds",
        "vehicles_total",
        "observed_mp",
        "observed_bus",
        "observed_truck",
        "q_per_hour",
        "c_per_hour",
        "lanes",
        "lle_m",
        "c0_smp_per_lane",
        "fcle",
        "dj",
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

    # Grid satu jam + fitur hari dan lag sesuai notebook. Celah sengaja tidak diimputasi.
    rows = []
    for direction in DIRECTIONS:
        part = df[df["direction"] == direction].set_index("period_start").sort_index()
        if part.empty:
            continue
        idx = pd.date_range(
            part.index.min(), part.index.max(), freq="h", tz="Asia/Jakarta"
        )
        series = part["dj"].reindex(idx)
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
    counts["model_rows"] = len(model_df)
    counts["hari_unik"] = int(df["period_start"].dt.date.nunique())
    counts["periode_awal"] = df["period_start"].min()
    counts["periode_akhir"] = df["period_start"].max()
    return df, model_df, counts


def metric_row(y_true: np.ndarray, pred: np.ndarray) -> dict:
    y_true, pred = np.asarray(y_true, float), np.asarray(pred, float)
    nonzero = y_true != 0
    return {
        "R²": r2_score(y_true, pred),
        "MAE": mean_absolute_error(y_true, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, pred))),
        "MAPE": float(
            np.mean(np.abs((y_true[nonzero] - pred[nonzero]) / y_true[nonzero])) * 100
        ),
    }


def fit_rf(
    train_x: pd.DataFrame, train_y: pd.Series, cfg: dict
) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=1,
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
    ).fit(train_x[FEATURES], train_y)


def make_split(model_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Holdout kronologis 80/20 per arah: masa lalu melatih, masa depan menguji."""
    train_parts, test_parts = [], []
    for direction in DIRECTIONS:
        part = model_df[model_df["direction"] == direction].sort_values("hour")
        if part.empty:
            continue
        cut = int(len(part) * 0.8)
        train_parts.append(part.iloc[:cut])
        test_parts.append(part.iloc[cut:])
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


def tune_rf(direction_train: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Tuning ringan 3-fold expanding window, sama seperti ruang RF notebook."""
    d = direction_train.sort_values("hour").reset_index(drop=True)
    n = len(d)
    folds = [
        (int(0.57 * n), int(0.71 * n)),
        (int(0.71 * n), int(0.85 * n)),
        (int(0.85 * n), n),
    ]
    trials, scores = [], []
    for cfg in RF_SPACE:
        fold_scores = []
        for start, end in folds:
            model = fit_rf(d.iloc[:start], d.iloc[:start]["dj"], cfg)
            pred = model.predict(d.iloc[start:end][FEATURES])
            actual = d.iloc[start:end]["dj"].to_numpy(float)
            nonzero = actual != 0
            fold_scores.append(
                float(
                    np.mean(np.abs((actual[nonzero] - pred[nonzero]) / actual[nonzero]))
                    * 100
                )
            )
        mean_mape = float(np.mean(fold_scores))
        trials.append({**cfg, "MAPE_cv": mean_mape})
        scores.append(mean_mape)
    return RF_SPACE[int(np.argmin(scores))], trials


@st.cache_resource(show_spinner=False)
def train_bundle(model_df: pd.DataFrame) -> dict:
    train, test = make_split(model_df)
    models, configs, metrics, predictions, trials = {}, {}, [], {}, {}
    for direction in DIRECTIONS:
        tr = (
            train[train["direction"] == direction]
            .sort_values("hour")
            .reset_index(drop=True)
        )
        te = (
            test[test["direction"] == direction]
            .sort_values("hour")
            .reset_index(drop=True)
        )
        if tr.empty:
            continue
        cfg, trial_rows = tune_rf(tr)
        trials[direction] = pd.DataFrame(trial_rows)
        model = fit_rf(tr, tr["dj"], cfg)
        configs[direction] = cfg
        models[direction] = model

        baseline_profile = tr.groupby("hour_num")["dj"].mean()
        baseline_train = (
            tr["hour_num"].map(baseline_profile).fillna(tr["dj"].mean()).to_numpy()
        )
        baseline_test = (
            te["hour_num"].map(baseline_profile).fillna(tr["dj"].mean()).to_numpy()
        )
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
                metrics.append(
                    {"Arah": direction, "Model": name, "Data": part, **metric_row(actual, pred)}
                )

    # Model final DSS dilatih ulang memakai seluruh data valid per arah.
    full_models = {}
    for direction in DIRECTIONS:
        all_d = (
            model_df[model_df["direction"] == direction]
            .sort_values("hour")
            .reset_index(drop=True)
        )
        if not all_d.empty:
            full_models[direction] = fit_rf(
                all_d, all_d["dj"], configs.get(direction, RF_SPACE[1])
            )
    importance = pd.DataFrame(
        {
            direction: full_models[direction].feature_importances_
            for direction in full_models
        },
        index=FEATURES,
    )
    return {
        "train": train,
        "test": test,
        "split_cut": train["hour"].max(),
        "models": models,
        "full_models": full_models,
        "configs": configs,
        "metrics": pd.DataFrame(metrics),
        "predictions": predictions,
        "trials": trials,
        "importance": importance,
    }


def classify(dj: float) -> str:
    """Klasifikasi PKJI sederhana: DJ >= 0,85 jenuh, selain itu tidak jenuh."""
    return "Jenuh" if dj >= THRESHOLD else "Tidak Jenuh"


# ---------------------------------------------------------------------------
# Statistik turunan
# ---------------------------------------------------------------------------
def build_stats(clean: pd.DataFrame) -> dict:
    df = clean.copy()
    df["jam"] = df["period_start"].dt.hour
    df["hari"] = df["period_start"].dt.dayofweek
    df["akhir_pekan"] = (df["hari"] >= 5).astype(int)

    hourly = (
        df.pivot_table(index="jam", columns="direction", values="dj", aggfunc="mean")
        .reindex(range(24))
        .round(3)
    )
    hourly_n = (
        df.pivot_table(index="jam", columns="direction", values="dj", aggfunc="count")
        .reindex(range(24))
        .fillna(0)
        .astype(int)
    )
    heat = (
        df.pivot_table(index="hari", columns="jam", values="dj", aggfunc="mean")
        .reindex(index=range(7), columns=range(24))
    )
    heat_n = (
        df.pivot_table(index="hari", columns="jam", values="dj", aggfunc="count")
        .reindex(index=range(7), columns=range(24))
        .fillna(0)
        .astype(int)
    )

    segments = []
    for direction in DIRECTIONS:
        for wk, wk_name in [(0, "Hari kerja"), (1, "Akhir pekan")]:
            part = df[(df["direction"] == direction) & (df["akhir_pekan"] == wk)]
            g = part.groupby("jam")["dj"].agg(["mean", "count"])
            g = g[g["count"] >= 8]
            if g.empty:
                continue
            peak_hour = int(g["mean"].idxmax())
            peak_val = float(g["mean"].max())
            active = g[g["mean"] >= peak_val - 0.12].index.tolist()
            start_h, end_h = int(min(active)), int(max(active))
            segments.append(
                {
                    "direction": direction,
                    "pekan": wk_name,
                    "peak_hour": peak_hour,
                    "peak_dj": peak_val,
                    "start": start_h,
                    "end": end_h,
                    "rata_rata": float(part["dj"].mean()),
                    "n": int(len(part)),
                    "jenuh_share": float((part["dj"] >= THRESHOLD).mean()),
                }
            )

    overall = []
    for direction in DIRECTIONS:
        part = df[df["direction"] == direction]
        overall.append(
            {
                "direction": direction,
                "mean": float(part["dj"].mean()),
                "median": float(part["dj"].median()),
                "p90": float(part["dj"].quantile(0.9)),
                "max": float(part["dj"].max()),
                "jenuh_share": float((part["dj"] >= THRESHOLD).mean()),
                "count": int(len(part)),
            }
        )
    return {
        "hourly": hourly,
        "hourly_n": hourly_n,
        "heat": heat,
        "heat_n": heat_n,
        "segments": segments,
        "overall": overall,
        "jenuh_rows": int((df["dj"] >= THRESHOLD).sum()),
        "total_rows": int(len(df)),
        "hour_counts": df.groupby("jam").size().to_dict(),
    }


# ---------------------------------------------------------------------------
# Grafik
# ---------------------------------------------------------------------------
def style_fig(fig: go.Figure, height: int, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=margin or dict(l=12, r=12, t=44, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Barlow, sans-serif", color=INK, size=13),
        title_font=dict(family="Barlow Condensed, sans-serif", size=20, color=INK),
        legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#101820", bordercolor=LINE, font=dict(family="Barlow", color=INK)),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False, linecolor=LINE,
                     tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="rgba(255,255,255,.06)", zeroline=False, linecolor=LINE,
                     tickfont=dict(color=MUTED))
    return fig


def fig_heatmap(stats: dict, selected_date: date | None = None) -> go.Figure:
    heat = stats["heat"]
    custom = heat.round(3).values
    fig = go.Figure(
        go.Heatmap(
            z=heat.values,
            x=list(range(24)),
            y=DAY_SHORT,
            colorscale=[[0, "#0d1b22"], [0.45, "#1d3b3a"], [0.72, "#b07a1e"], [1, "#ff5a5f"]],
            zmin=0.15,
            zmax=0.9,
            customdata=custom,
            hovertemplate="%{y} %{x}:00 WIB<br>Rata-rata DJ <b>%{z:.3f}</b><extra></extra>",
            colorbar=dict(
                title=dict(text="DJ", font=dict(color=MUTED, size=11)),
                tickfont=dict(color=MUTED, size=11),
                tickvals=[0.3, 0.5, 0.7, 0.9],
                tickformat=".1f",
                thickness=12,
                len=0.92,
                outlinewidth=0,
            ),
            xgap=2,
            ygap=2,
        )
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(24)),
        ticktext=[f"{h:02d}" for h in range(24)],
        title_text="Jam (WIB)",
        title_font=dict(color=MUTED, size=12),
    )
    fig.update_yaxes(autorange="reversed", title_text="Hari", title_font=dict(color=MUTED, size=12))
    if selected_date:
        fig.update_layout(title_text=f"Peta jam × hari · tanggal acuan {selected_date:%d/%m/%Y}")
    fig.add_shape(
        type="rect",
        x0=-0.5,
        x1=23.5,
        y0=4.5,
        y1=6.5,
        line=dict(color="rgba(255,255,255,.18)", width=1),
        fillcolor="rgba(255,255,255,.02)",
        layer="below",
    )
    return style_fig(fig, 360, dict(l=52, r=92, t=16, b=44))


def fig_hourly(
    stats: dict, selected: str | None = None, selected_date: date | None = None
) -> go.Figure:
    fig = go.Figure()
    for direction, color in [
        ("Arah_Cawang", AMBER),
        ("Arah_Slipi", MINT),
    ]:
        series = stats["hourly"][direction]
        fig.add_trace(
            go.Scatter(
                x=list(range(24)),
                y=series.values,
                mode="lines+markers",
                name=direction.replace("Arah_", ""),
                line=dict(color=color, width=3 if direction == selected else 2, shape="linear"),
                marker=dict(size=5 if direction == selected else 4, color=color),
                opacity=1 if (selected is None or direction == selected) else 0.35,
                hovertemplate="%{x}:00 WIB<br>Rata-rata DJ <b>%{y:.3f}</b><extra></extra>",
            )
        )
    fig.add_hline(
        y=THRESHOLD,
        line=dict(color=ROSE, width=1.5, dash="dash"),
        annotation_text="Ambang jenuh 0,85",
        annotation_font=dict(color=ROSE, size=12),
        annotation_position="top right",
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(24)),
        ticktext=[f"{h:02d}" for h in range(24)],
        title_text="Jam (WIB)",
        title_font=dict(color=MUTED, size=12),
    )
    fig.update_yaxes(range=[0, 1], title_text="Rata-rata DJ", title_font=dict(color=MUTED, size=12))
    if selected_date:
        fig.update_layout(title_text=f"Profil per jam · tanggal acuan {selected_date:%d/%m/%Y}")
    return style_fig(fig, 310, dict(l=48, r=16, t=38, b=44))


def fig_validation(bundle: dict) -> go.Figure:
    rows = []
    test = bundle["test"]
    for direction in DIRECTIONS:
        part = test[test["direction"] == direction].sort_values("hour")
        pred = bundle["predictions"].get((direction, "RandomForest", "test"))
        if part.empty:
            continue
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=part["hour"],
                y=part["dj"],
                mode="lines+markers",
                name="Aktual",
                line=dict(color=INK, width=1.8),
                marker=dict(size=4),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=part["hour"],
                y=pred,
                mode="lines",
                name="Random Forest",
                line=dict(color=AMBER, width=2.4),
            )
        )
        fig.add_hline(y=THRESHOLD, line=dict(color=ROSE, width=1.2, dash="dot"))
        fig.update_layout(title=f"{direction} · data uji 20% terakhir")
        fig.update_yaxes(range=[0, 1], title_text="DJ", title_font=dict(color=MUTED, size=12))
        rows.append(style_fig(fig, 260, dict(l=48, r=16, t=44, b=36)))
    return rows


def fig_importance(bundle: dict) -> go.Figure:
    imp = bundle["importance"].copy()
    labels = {
        "jam": "Jam",
        "hari": "Hari",
        "akhir_pekan": "Akhir pekan",
        "dj_1jam_lalu": "DJ 1 jam lalu",
    }
    fig = go.Figure()
    for direction, color in [("Arah_Cawang", AMBER), ("Arah_Slipi", MINT)]:
        fig.add_trace(
            go.Bar(
                y=[labels[f] for f in imp.index],
                x=imp[direction],
                name=direction.replace("Arah_", ""),
                orientation="h",
                marker=dict(color=color),
                hovertemplate="%{y}<br>Kepentingan <b>%{x:.2f}</b><extra></extra>",
            )
        )
    fig.update_layout(barmode="group", title="Fitur yang paling menentukan prediksi")
    fig.update_xaxes(range=[0, 1], title_text="Kepentingan fitur", title_font=dict(color=MUTED, size=12))
    fig.update_yaxes(autorange="reversed")
    return style_fig(fig, 290, dict(l=110, r=16, t=44, b=40))


# ---------------------------------------------------------------------------
# Komponen UI
# ---------------------------------------------------------------------------
def top_bar(counts: dict | None) -> None:
    if counts:
        chip = (
            f"Data {counts['periode_awal']:%d} {counts['periode_awal']:%b} "
            f"{counts['periode_awal']:%Y} – {counts['periode_akhir']:%d} "
            f"{counts['periode_akhir']:%b} {counts['periode_akhir']:%Y} · {counts['hari_unik']} hari"
        )
    else:
        chip = "Dataset otomatis dari Google Drive"
    st.markdown(
        f"""
        <div class="corridor-bar">
          <div class="brand">
            <div class="brand-mark">DJ</div>
            <div>
              <div class="brand-name">DSS Arus Lalu Lintas</div>
              <div class="brand-sub">Arah Cawang · Arah Slipi · PKJI 2023</div>
            </div>
          </div>
          <div class="bar-chip">{chip}</div>
          <div class="bar-legend">
            <span><span class="dot" style="background:{MINT}"></span>Tidak Jenuh &lt; 0,85</span>
            <span><span class="dot" style="background:{ROSE}"></span>Jenuh ≥ 0,85</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def result_panel(
    direction: str, selected_date: date, day_name: str, hour: int, dj: float
) -> None:
    status = classify(dj)
    pill_class = "pill-jenuh" if status == "Jenuh" else "pill-safe"
    color = ROSE if status == "Jenuh" else MINT
    marker = max(0, min(100, dj * 100))
    st.markdown(
        f"""
        <div class="result">
          <div class="result-head">
            <div>
              <div class="result-label">DJ prediksi</div>
              <div class="result-value" style="color:{color}">{dj:.3f}</div>
              <div class="result-sub">{direction} · {selected_date:%d %b %Y} · {day_name} · {int(hour):02d}:00 WIB</div>
            </div>
            <div class="pill {pill_class}">{status}</div>
          </div>
          <div class="gauge">
            <div class="gauge-track">
              <div class="gauge-marker" style="left:{marker}%"></div>
            </div>
            <div class="gauge-scale"><span>0,00</span><span>Jenuh 0,85</span><span>1,00</span></div>
          </div>
          <div class="result-sentence">
            {direction} pada {day_name}, {selected_date:%d %B %Y}, jam {int(hour):02d}:00 WIB diprediksi memiliki DJ
            <b>{dj:.3f}</b> dan terindikasi <b style="color:{color}">{status}</b>.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def stat_tile(label: str, value: str, note: str) -> str:
    return (
        f'<div class="tile"><div class="tile-label">{label}</div>'
        f'<div class="tile-value">{value}</div><div class="tile-note">{note}</div></div>'
    )


def date_context(selected_date: date, counts: dict) -> tuple[str, str, str]:
    """Konteks tanggal untuk UI; tanggal tidak pernah dikirim sebagai fitur model."""
    data_start = counts["periode_awal"].date()
    data_end = counts["periode_akhir"].date()
    day_name = DAY_NAMES[selected_date.weekday()]
    if selected_date in HOLIDAYS:
        holiday_context = (
            f"⚠️ Tanggal merah/libur — {HOLIDAYS[selected_date]}, "
            "pola berisiko beda, keyakinan rendah"
        )
    elif selected_date.weekday() >= 5:
        holiday_context = "⚠️ Akhir pekan — pola berisiko beda, keyakinan lebih rendah"
    else:
        holiday_context = ""

    if data_start <= selected_date <= data_end:
        month_names = [
            "Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
            "Jul", "Agu", "Sep", "Okt", "Nov", "Des",
        ]
        start_label = f"{data_start.day} {month_names[data_start.month - 1]} {data_start.year}"
        end_label = f"{data_end.day} {month_names[data_end.month - 1]} {data_end.year}"
        range_context = (
            f"✅ Dalam rentang data ({start_label} – {end_label})"
        )
    else:
        range_context = ""
    return day_name, range_context, holiday_context


def render_detail(stats: dict, counts: dict) -> None:
    segments = stats["segments"]
    if not segments:
        st.info("Belum cukup data untuk membaca jendela jam efektif.")
        return
    cards = []
    for seg in segments:
        jam_range = f"{seg['start']:02d}:00–{seg['end']:02d}:00 WIB"
        peak_range = f"{seg['peak_hour']:02d}:00 WIB"
        cards.append(
            f'<div class="seg-card"><div class="k">{seg["direction"].replace("Arah_", "Arah ")} · '
            f'{seg["pekan"]}</div><div class="v">{jam_range}</div>'
            f'<div class="m">Puncak rata-rata {seg["peak_dj"]:.3f} pada {peak_range} · '
            f'rata-rata {seg["rata_rata"]:.3f} · {seg["jenuh_share"] * 100:.1f}% jam tergolong Jenuh</div></div>'
        )
    st.markdown(
        f"""
        <div class="detail-box">
          <h4>Kapan prediksi ini efektif dipakai?</h4>
          <div class="seg">{''.join(cards)}</div>
          <p class="small-note">
            Jendela jam dihitung dari jam-jam yang rata-rata DJ-nya berada dalam 0,12 dari puncak,
            hanya memakai jam dengan minimal 8 sampel. Di luar jendela ini nilai DJ umumnya rendah
            (dini hari dan malam setelah 18:00), sehingga prediksi kurang informatif.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def selected_date_rows(clean: pd.DataFrame, selected_date: date) -> pd.DataFrame:
    """Ringkasan observasi aktual untuk tanggal yang dipilih pada form prediksi."""
    part = clean[clean["period_start"].dt.date == selected_date].copy()
    if part.empty:
        return pd.DataFrame(columns=["Tanggal", "Hari", "Jam", *DIRECTIONS, "Sampel"])

    part["jam"] = part["period_start"].dt.hour
    part["Hari"] = DAY_NAMES[selected_date.weekday()]
    pivot = part.pivot_table(
        index="jam", columns="direction", values="dj", aggfunc="mean"
    ).reindex(columns=DIRECTIONS)
    samples = part.groupby("jam").size()
    rows = []
    for hour, values in pivot.iterrows():
        rows.append(
            {
                "Tanggal": selected_date.strftime("%d/%m/%Y"),
                "Hari": DAY_NAMES[selected_date.weekday()],
                "Jam": f"{int(hour):02d}:00",
                "Arah_Cawang": round(float(values.get("Arah_Cawang", np.nan)), 3),
                "Arah_Slipi": round(float(values.get("Arah_Slipi", np.nan)), 3),
                "Sampel": int(samples.get(hour, 0)),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Aplikasi
# ---------------------------------------------------------------------------
def main() -> None:
    # Dataset dimuat lebih dulu agar dashboard statistik selalu bisa ditampilkan.
    if "clean" not in st.session_state:
        source = DATA_SOURCE if os.path.exists(DATA_SOURCE) else DEFAULT_URL
        if not source:
            top_bar(None)
            st.error(
                "Dataset tidak ditemukan. Letakkan CSV di data/dummy_agregat_sep_des.csv "
                "atau isi DATASET_PATH/GOOGLE_DRIVE_FILE_ID."
            )
            st.stop()
        try:
            raw = load_csv(source)
            clean_df, model_df, counts = preprocess(raw)
        except Exception as exc:
            top_bar(None)
            st.error(f"Data belum dapat diproses: {exc}")
            st.info(
                "Pastikan CSV memiliki kolom period_start, period_end, direction, "
                "period_complete, vehicles_total, dan dj."
            )
            st.stop()
        st.session_state["clean"] = clean_df
        st.session_state["model_df"] = model_df
        st.session_state["counts"] = counts
    clean = st.session_state["clean"]
    model_df = st.session_state["model_df"]
    counts = st.session_state["counts"]

    top_bar(counts)
    stats = build_stats(clean)

    rail, dash = st.columns([0.9, 2.5], gap="large")

    # ---------------- Rail: konsol prediksi ----------------
    with rail:
        st.markdown(
            '<div class="rail-head"><div class="rail-title">Prediksi DJ</div></div>'
            '<div class="rail-note">Masukkan arah, tanggal, jam, dan DJ satu jam sebelumnya. '
            "Model Random Forest dilatih otomatis dari dataset terbaru.</div>",
            unsafe_allow_html=True,
        )
        data_start = counts["periode_awal"].date()
        data_end = counts["periode_akhir"].date()
        # Tanggal historis hanya dipakai untuk membaca konteks/dashboard.
        selected_date = st.date_input(
            "Tanggal Historis",
            value=data_start,
            min_value=data_start,
            max_value=data_end,
            format="DD/MM/YYYY",
            help="Pilih tanggal yang tersedia di dalam dataset historis.",
        )
        day_name, range_context, holiday_context = date_context(selected_date, counts)
        context_html = (
            f'<div class="small-note" style="margin:6px 0 10px">'
            f'<b>{day_name}</b> · {range_context}'
            f'{f"<br>{holiday_context}" if holiday_context else ""}'
            "</div>"
        )
        st.markdown(context_html, unsafe_allow_html=True)
        future_start = data_end + timedelta(days=1)
        with st.form("main_prediction_form", clear_on_submit=False):
            prediction_date = st.date_input(
                "Tanggal Prediksi",
                value=future_start,
                min_value=future_start,
                format="DD/MM/YYYY",
                help="Pilih tanggal masa depan setelah periode data historis.",
            )
            prediction_day_name = DAY_NAMES[prediction_date.weekday()]
            st.markdown(
                f'<div class="small-note" style="margin:-4px 0 10px">'
                f'Hari prediksi: <b>{prediction_day_name}</b>'
                "</div>",
                unsafe_allow_html=True,
            )
            direction = st.selectbox("Arah lalu lintas", DIRECTIONS)
            hour = st.number_input(
                "Jam (0–23 WIB)", min_value=0, max_value=23, value=8, step=1
            )
            lag = st.number_input(
                "DJ 1 jam sebelumnya",
                min_value=0.0,
                max_value=1.0,
                value=0.500,
                step=0.001,
                format="%.3f",
                help="Nilai DJ aktual pada satu jam sebelum waktu yang diprediksi.",
            )
            submitted = st.form_submit_button("Prediksi DJ", use_container_width=True)

        if submitted:
            with st.spinner("Melatih model dari dataset…"):
                bundle = train_bundle(model_df)
            day_idx = DAY_NAMES.index(prediction_day_name)
            features = pd.DataFrame(
                [
                    {
                        "jam": int(hour),
                        "hari": int(day_idx),
                        "akhir_pekan": int(day_idx >= 5),
                        "dj_1jam_lalu": float(lag),
                    }
                ]
            )
            dj = float(
                np.clip(
                    bundle["full_models"][direction].predict(features[FEATURES])[0],
                    0,
                    1,
                )
            )
            st.session_state["result"] = {
                "direction": direction,
                "selected_date": prediction_date,
                "day_name": prediction_day_name,
                "hour": int(hour),
                "lag": float(lag),
                "dj": dj,
            }
        result = st.session_state.get("result")
        if result:
            result_panel(
                result["direction"],
                result["selected_date"],
                result["day_name"],
                result["hour"],
                result["dj"],
            )
            if result["hour"] not in stats["hour_counts"]:
                st.markdown(
                    '<div class="small-note">Catatan: belum ada observasi historis pada jam ini, '
                    "sehingga prediksi bertumpu pada pola fitur model.</div>",
                    unsafe_allow_html=True,
                )
            if result["day_name"] in ("Sabtu", "Minggu") and result["direction"]:
                st.markdown(
                    '<div class="small-note">Akhir pekan punya pola berbeda: puncak bergeser '
                    "ke pagi–siang dan nilainya umumnya lebih rendah.</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                '<div class="small-note" style="margin-top:12px">Hasil prediksi akan muncul '
                "di panel ini setelah tombol ditekan.</div>",
                unsafe_allow_html=True,
            )

    # ---------------- Kanan: dashboard statistik ----------------
    with dash:
        st.markdown(
            '<div class="dash-head"><div>'
            '<h2 class="dash-title">Kapan kemacetan terjadi?</h2>'
            f'<p class="dash-caption">Tanggal acuan: <b>{selected_date:%d/%m/%Y}</b> · '
            f'{day_name}. Dibaca dari data historis per arah. Jam efektif berarti '
            "rata-rata Derajat Kejenuhan mendekati puncak; prediksi paling berguna di jendela itu.</p>"
            "</div></div>",
            unsafe_allow_html=True,
        )

        seg_weekday = [s for s in stats["segments"] if s["pekan"] == "Hari kerja"]
        seg_weekend = [s for s in stats["segments"] if s["pekan"] == "Akhir pekan"]
        if seg_weekday and seg_weekend:
            wk_peak = max(seg_weekday, key=lambda s: s["peak_dj"])
            we_peak = max(seg_weekend, key=lambda s: s["peak_dj"])
            tiles = "".join(
                [
                    stat_tile(
                        "Jendela hari kerja",
                        f"{wk_peak['start']:02d}:00–{wk_peak['end']:02d}:00",
                        f"Puncak {wk_peak['peak_hour']:02d}:00 · {wk_peak['direction'].replace('Arah_', 'Arah ')} · DJ {wk_peak['peak_dj']:.3f}",
                    ),
                    stat_tile(
                        "Jendela akhir pekan",
                        f"{we_peak['start']:02d}:00–{we_peak['end']:02d}:00",
                        f"Puncak {we_peak['peak_hour']:02d}:00 · {we_peak['direction'].replace('Arah_', 'Arah ')} · DJ {we_peak['peak_dj']:.3f}",
                    ),
                    stat_tile(
                        "Jam tergolong Jenuh",
                        f"{stats['jenuh_rows']} / {stats['total_rows']}",
                        f"{(stats['jenuh_rows'] / stats['total_rows']) * 100:.1f}% observasi mencapai DJ ≥ 0,85",
                    ),
                    stat_tile(
                        "Jam tanpa data",
                        "00–04, 06–07, 23",
                        "Tidak ada observasi; prediksi di jam ini kurang terdukung data",
                    ),
                ]
            )
            st.markdown(f'<div class="tiles">{tiles}</div>', unsafe_allow_html=True)

        tabs = st.tabs(
            ["Peta jam × hari", "Profil per jam", "Jendela efektif", "Model & validasi"]
        )

        with tabs[0]:
            st.plotly_chart(
                fig_heatmap(stats, selected_date),
                use_container_width=True,
                theme=None,
                config={"displayModeBar": False},
            )
            st.markdown(
                '<div class="small-note">Warna gelap = rata-rata DJ rendah, kuning–merah = '
                f'tinggi. Tanggal acuan: <b>{selected_date:%d/%m/%Y}</b> ({day_name}). '
                "Baris Sabtu–Minggu dibingkai karena polanya berbeda dari hari kerja.</div>",
                unsafe_allow_html=True,
            )

        with tabs[1]:
            selected = st.radio(
                "Sorot arah",
                ["Kedua arah", *DIRECTIONS],
                horizontal=True,
                label_visibility="collapsed",
            )
            st.plotly_chart(
                fig_hourly(
                    stats,
                    None if selected == "Kedua arah" else selected,
                    selected_date,
                ),
                use_container_width=True,
                theme=None,
                config={"displayModeBar": False},
            )
            hour_rows = []
            for hour in range(24):
                count = int(stats["hourly_n"].loc[hour].max()) if hour in stats["hourly_n"].index else 0
                if count == 0:
                    continue
                hour_rows.append(
                    {
                        "Jam": f"{hour:02d}:00",
                        "Arah_Cawang": round(float(stats["hourly"].loc[hour, "Arah_Cawang"]), 3),
                        "Arah_Slipi": round(float(stats["hourly"].loc[hour, "Arah_Slipi"]), 3),
                        "Sampel": int(count),
                    }
                )
            st.dataframe(pd.DataFrame(hour_rows), hide_index=True, use_container_width=True)
            st.markdown(
                f'<div class="detail-box" style="margin-top:12px"><h4>Observasi tanggal {selected_date:%d/%m/%Y} · {day_name}</h4>'
                '<p class="small-note" style="margin-top:4px">Nilai DJ aktual pada tanggal yang dipilih. '
                'Grafik di atas tetap menampilkan rata-rata historis semua tanggal.</p></div>',
                unsafe_allow_html=True,
            )
            date_rows = selected_date_rows(clean, selected_date)
            if date_rows.empty:
                st.info(f"Belum ada observasi pada tanggal {selected_date:%d/%m/%Y}.")
            else:
                st.dataframe(date_rows, hide_index=True, use_container_width=True)

        with tabs[2]:
            render_detail(stats, counts)

        with tabs[3]:
            bundle = train_bundle(model_df)
            metrics = bundle["metrics"]
            uji = metrics[metrics["Data"] == "Uji"].copy()
            pivot_cols = []
            for direction in DIRECTIONS:
                row = uji[(uji["Arah"] == direction) & (uji["Model"] == "RandomForest")]
                base = uji[(uji["Arah"] == direction) & (uji["Model"] == "Baseline")]
                if row.empty or base.empty:
                    continue
                r, b = row.iloc[0], base.iloc[0]
                pivot_cols.append(
                    stat_tile(
                        direction.replace("Arah_", "Arah "),
                        f"R² {r['R²']:.3f}",
                        f"MAE {r['MAE']:.3f} · RMSE {r['RMSE']:.3f} · baseline R² {b['R²']:.3f}",
                    )
                )
            if pivot_cols:
                cfg_all = bundle["configs"]
                depth_txt = " · ".join(
                    f"{d.replace('Arah_', '')} depth {c['max_depth']}"
                    for d, c in cfg_all.items()
                )
                pivot_cols.append(
                    stat_tile(
                        "Data latih / uji",
                        f"{len(bundle['train'])} / {len(bundle['test'])}",
                        f"Baris fitur per arah · uji mulai {bundle['split_cut']:%d %b %Y %H:%M} WIB",
                    )
                )
                pivot_cols.append(
                    stat_tile(
                        "Konfigurasi terpilih",
                        "Random Forest",
                        depth_txt + " · 200 pohon, CV 3-fold",
                    )
                )
                st.markdown(f'<div class="tiles">{"".join(pivot_cols)}</div>', unsafe_allow_html=True)
            st.caption(
                f"Split kronologis 80/20 per arah: data uji adalah 20% observasi terakhir "
                f"(mulai {bundle['split_cut']:%d %b %Y %H:%M} WIB)."
            )
            for fig in fig_validation(bundle):
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    theme=None,
                    config={"displayModeBar": False},
                )
            st.plotly_chart(
                fig_importance(bundle),
                use_container_width=True,
                theme=None,
                config={"displayModeBar": False},
            )
            with st.expander("Hyperparameter & skor cross-validation"):
                for direction in DIRECTIONS:
                    cfg = bundle["configs"].get(direction)
                    if not cfg:
                        continue
                    st.markdown(
                        f"**{direction}** — terpilih `max_depth={cfg['max_depth']}`, "
                        f"`min_samples_leaf={cfg['min_samples_leaf']}`"
                    )
                    st.dataframe(
                        bundle["trials"][direction].round(3),
                        hide_index=True,
                        use_container_width=True,
                    )


if __name__ == "__main__":
    main()
