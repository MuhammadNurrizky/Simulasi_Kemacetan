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
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from statsmodels.tsa.statespace.sarimax import SARIMAX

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

def _secret(key: str) -> str:
    """Baca dari .env, atau dari secrets.toml di Streamlit Cloud."""
    value = os.getenv(key, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


DEFAULT_FILE_ID = _secret("GOOGLE_DRIVE_FILE_ID")
DEFAULT_URL = (
    f"https://drive.google.com/uc?export=download&id={DEFAULT_FILE_ID}"
    if DEFAULT_FILE_ID
    else ""
)
LOCAL_DATASET = os.path.join(
    os.path.dirname(__file__), "data", "dummy_agregat_sep_des.csv"
)
DATA_SOURCE = _secret("DATASET_PATH") or LOCAL_DATASET
FEATURES = ["jam", "hari", "akhir_pekan", "dj_1jam_lalu"]
SCALE_COLS = ["dj_1jam_lalu"]
DIRECTIONS = ["Arah_Cawang", "Arah_Slipi"]
DAY_NAMES = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
DAY_SHORT = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
BULAN = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]
BULAN_SINGKAT = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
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
MODEL_NAMES = ["SARIMAX", "SVR", "RandomForest", "MLP"]
MODEL_LABELS = {
    "SARIMAX": "SARIMAX",
    "SVR": "SVR",
    "RandomForest": "Random Forest",
    "MLP": "MLP",
}
MODEL_SPACES = {
    "SARIMAX": [
        {"order": (1, 0, 0), "use_exog": True},
        {"order": (1, 0, 1), "use_exog": True},
        {"order": (1, 0, 0), "use_exog": False},
    ],
    "SVR": [
        {"C": 1, "epsilon": 0.05},
        {"C": 10, "epsilon": 0.05},
        {"C": 100, "epsilon": 0.05},
        {"C": 10, "epsilon": 0.1},
    ],
    "RandomForest": RF_SPACE,
    "MLP": [
        {"hidden_layer_sizes": (16, 8), "alpha": 0.01},
        {"hidden_layer_sizes": (32, 16), "alpha": 0.1},
        {"hidden_layer_sizes": (8,), "alpha": 0.1},
    ],
}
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
[data-testid="stDateInput"] > div > div{
  background:rgba(255,255,255,.05) !important; border:1px solid var(--line) !important;
  border-radius:10px !important; color:var(--ink) !important; min-height:42px;
}
[data-testid="stDateInput"] input{
  background:transparent !important; color:var(--ink) !important;
  font:500 .88rem 'Barlow' !important; -webkit-text-fill-color:var(--ink) !important;
}
[data-testid="stDateInput"] button{ color:var(--muted) !important; }
[data-baseweb="select"] * , .stNumberInput input{ color:var(--ink) !important; font:500 .95rem 'Barlow' !important; }
.filter-label{ font:600 .72rem 'Barlow'; letter-spacing:.07em; text-transform:uppercase;
  color:var(--muted); margin-bottom:5px; }
.filter-note{ font:500 .76rem/1.4 'Barlow'; color:var(--muted); margin-top:5px; }
.filter-chip{ display:inline-flex; align-items:center; gap:6px; margin-top:7px; padding:5px 10px;
  border:1px solid var(--line); border-radius:999px; background:rgba(255,255,255,.04);
  font:600 .74rem 'Barlow'; color:var(--ink); }
.filter-chip .dot{ width:7px; height:7px; margin-right:0; }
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
.model-table{ width:100%; border-collapse:separate; border-spacing:0; margin-top:10px;
  background:var(--panel); border:1px solid var(--line); border-radius:14px; overflow:hidden;
  font:500 .82rem 'Barlow'; }
.model-table th{ text-align:right; font:600 .68rem 'Barlow'; text-transform:uppercase;
  letter-spacing:.06em; color:var(--muted); padding:10px 12px; border-bottom:1px solid var(--line); }
.model-table th:first-child, .model-table td:first-child{ text-align:left; }
.model-table td{ text-align:right; padding:9px 12px; border-bottom:1px solid rgba(255,255,255,.05);
  font-variant-numeric:tabular-nums; }
.model-table tr:last-child td{ border-bottom:0; }
.model-table tr.best td{ background:rgba(255,194,71,.07); }
.model-table tr.best td:first-child{ color:var(--amber); font-weight:600; }
.model-table .tag{ display:inline-block; margin-left:7px; padding:2px 7px; border-radius:999px;
  background:rgba(255,194,71,.16); color:var(--amber); font:600 .64rem 'Barlow'; vertical-align:1px; }
.model-grid{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; margin-top:12px; }
.model-card{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:14px 16px 10px; }
.model-card h5{ font:700 1.08rem/1.1 'Barlow Condensed'; margin:0 0 4px; }
.model-card .small-note{ margin-top:0; }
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
  .model-grid{ grid-template-columns:1fr; }
  .model-table{ font-size:.76rem; }
  .model-table th, .model-table td{ padding:8px 8px; }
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


def encode_dummy(x: pd.DataFrame) -> pd.DataFrame:
    """Dummy jam (ref 23) dan hari (ref 6) untuk model non-pohon."""
    x = pd.DataFrame(x).copy()
    out = pd.DataFrame(index=x.index)
    jam = x["jam"].astype(int)
    hari = x["hari"].astype(int)
    for h in range(23):
        out[f"jam_{h}"] = (jam == h).astype(int)
    for d in range(6):
        out[f"hari_{d}"] = (hari == d).astype(int)
    for col in x.columns:
        if col not in ("jam", "hari"):
            out[col] = x[col].values
    return out


class MLPScaled:
    """MLP dengan target distandardisasi dari data fit lalu dikembalikan ke skala DJ."""

    def __init__(self, **kw):
        self.kw = kw

    def fit(self, x, y):
        y = np.asarray(y, float)
        self.mu_ = float(np.mean(y))
        self.sd_ = float(np.std(y)) or 1.0
        self.m = MLPRegressor(
            solver="adam",
            max_iter=3000,
            early_stopping=False,
            random_state=42,
            **self.kw,
        )
        self.m.fit(x, (y - self.mu_) / self.sd_)
        return self

    def predict(self, x):
        return self.m.predict(x) * self.sd_ + self.mu_


def fit_rf(
    train_x: pd.DataFrame, train_y: pd.Series, cfg: dict
) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=1,
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
    ).fit(train_x[FEATURES], train_y)


def fit_model(name: str, cfg: dict, x: pd.DataFrame, y: pd.Series):
    """Fit salah satu dari empat model kandidat notebook."""
    y = np.asarray(y, float)
    if name == "RandomForest":
        return fit_rf(x, y, cfg)
    if name == "SARIMAX":
        exog = encode_dummy(x).to_numpy(float) if cfg.get("use_exog", True) else None
        model = SARIMAX(
            y,
            exog=exog,
            order=cfg["order"],
            trend="n",
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        return model.fit(disp=False, maxiter=200)
    if name == "SVR":
        return SVR(gamma="scale", C=cfg["C"], epsilon=cfg["epsilon"]).fit(
            encode_dummy(x), y
        )
    if name == "MLP":
        return MLPScaled(
            hidden_layer_sizes=cfg["hidden_layer_sizes"], alpha=cfg["alpha"]
        ).fit(encode_dummy(x), y)
    raise ValueError(name)


def predict_model(
    name: str, model, x: pd.DataFrame, cfg: dict, n_fit: int
) -> np.ndarray:
    """Prediksi pada x; n_fit = jumlah baris data fit untuk offset SARIMAX."""
    if name == "SARIMAX":
        exog = encode_dummy(x).to_numpy(float) if cfg.get("use_exog", True) else None
        pred = model.predict(start=n_fit, end=n_fit + len(x) - 1, exog=exog)
        return np.asarray(pred, float)
    if name in ("SVR", "MLP"):
        return np.asarray(model.predict(encode_dummy(x)), float)
    return np.asarray(model.predict(x[FEATURES]), float)


def make_split(model_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split kronologis + stratified per akhir pekan (80/20 atas jam unik).

    Setiap strata (hari kerja dan akhir pekan) mengambil 20% jam paling akhir
    sebagai data uji, dan jam yang sama untuk Cawang & Slipi selalu masuk sisi
    yang sama. Mengikuti sel 3.7 di main.ipynb.
    """
    unique_hours = (
        model_df.drop_duplicates("hour")[["hour", "akhir_pekan"]]
        .sort_values("hour")
    )
    test_hours: set[pd.Timestamp] = set()
    for flag in sorted(unique_hours["akhir_pekan"].unique()):
        part = unique_hours[unique_hours["akhir_pekan"] == flag].sort_values("hour")
        n_test = int(round(len(part) * 0.2))
        if n_test:
            test_hours.update(part["hour"].iloc[-n_test:])
    is_test = model_df["hour"].isin(test_hours)
    train = model_df.loc[~is_test].sort_values(["direction", "hour"]).reset_index(drop=True)
    test = model_df.loc[is_test].sort_values(["direction", "hour"]).reset_index(drop=True)
    return train, test


def _folds(n: int) -> list[tuple[int, int]]:
    return [
        (int(0.57 * n), int(0.71 * n)),
        (int(0.71 * n), int(0.85 * n)),
        (int(0.85 * n), n),
    ]


def tune_model(
    direction_train: pd.DataFrame, name: str
) -> tuple[dict, list[dict]]:
    """Tuning 3-fold expanding window per model, metrik seleksi MAPE validasi."""
    d = direction_train.sort_values("hour").reset_index(drop=True)
    folds = _folds(len(d))
    trials, scores = [], []
    for cfg in MODEL_SPACES[name]:
        fold_scores = []
        for start, end in folds:
            model = fit_model(name, cfg, d.iloc[:start][FEATURES], d.iloc[:start]["dj"])
            pred = predict_model(
                name, model, d.iloc[start:end][FEATURES], cfg, n_fit=start
            )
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
    best_idx = int(np.nanargmin(scores))
    return MODEL_SPACES[name][best_idx], trials


@st.cache_resource(show_spinner=False)
def train_bundle(model_df: pd.DataFrame) -> dict:
    train, test = make_split(model_df)
    # Scaling mengikuti notebook 3.8: StandardScaler untuk dj_1jam_lalu, fit
    # hanya pada data latih; fitur lain (dummy jam/hari & akhir_pekan) apa adanya.
    lag_scaler = StandardScaler().fit(train[SCALE_COLS])
    train_scaled = train.copy()
    test_scaled = test.copy()
    train_scaled[SCALE_COLS] = lag_scaler.transform(train[SCALE_COLS])
    if not test.empty:
        test_scaled[SCALE_COLS] = lag_scaler.transform(test[SCALE_COLS])

    models, configs, metrics, predictions, trials = {}, {}, [], {}, {}
    for direction in DIRECTIONS:
        tr = (
            train_scaled[train_scaled["direction"] == direction]
            .sort_values("hour")
            .reset_index(drop=True)
        )
        te = (
            test_scaled[test_scaled["direction"] == direction]
            .sort_values("hour")
            .reset_index(drop=True)
        )
        tr_raw = (
            train[train["direction"] == direction]
            .sort_values("hour")
            .reset_index(drop=True)
        )
        te_raw = (
            test[test["direction"] == direction]
            .sort_values("hour")
            .reset_index(drop=True)
        )
        if tr.empty:
            continue

        for name in MODEL_NAMES:
            cfg, trial_rows = tune_model(tr, name)
            trials[(direction, name)] = pd.DataFrame(trial_rows)
            model = fit_model(name, cfg, tr[FEATURES], tr["dj"])
            configs[(direction, name)] = cfg
            models[(direction, name)] = model
            pred_train = predict_model(
                name, model, tr[FEATURES], cfg, n_fit=0
            )
            pred_test = (
                predict_model(name, model, te[FEATURES], cfg, n_fit=len(tr))
                if not te.empty
                else np.array([])
            )
            predictions[(direction, name, "train")] = pred_train
            predictions[(direction, name, "test")] = pred_test
            for part_name, actual, pred in [
                ("Latih", tr_raw["dj"], pred_train),
                ("Uji", te_raw["dj"], pred_test),
            ]:
                if len(actual):
                    metrics.append(
                        {"Arah": direction, "Model": name, "Data": part_name,
                         **metric_row(actual, pred)}
                    )

    metrics_df = pd.DataFrame(metrics)
    best_models = best_model_by_direction(metrics_df[metrics_df["Data"] == "Uji"])

    # Model deployment DSS: model terbaik per arah (R² uji tertinggi) dilatih
    # ulang pada seluruh data valid. Importance tetap memakai Random Forest.
    full_scaler = StandardScaler().fit(model_df[SCALE_COLS])
    full_models, deployment, full_n_fit, importance_parts = {}, {}, {}, {}
    for direction in DIRECTIONS:
        all_d = (
            model_df[model_df["direction"] == direction]
            .sort_values("hour")
            .reset_index(drop=True)
        )
        if all_d.empty:
            continue
        all_scaled = all_d.copy()
        all_scaled[SCALE_COLS] = full_scaler.transform(all_d[SCALE_COLS])
        dep_name = best_models.get(direction, "RandomForest")
        dep_cfg = configs.get((direction, dep_name), MODEL_SPACES[dep_name][0])
        full_models[direction] = fit_model(
            dep_name, dep_cfg, all_scaled[FEATURES], all_d["dj"]
        )
        deployment[direction] = dep_name
        full_n_fit[direction] = len(all_d)
        if dep_name == "RandomForest":
            rf_ref = full_models[direction]
        else:
            rf_ref = fit_rf(
                all_scaled[FEATURES],
                all_d["dj"],
                configs.get((direction, "RandomForest"), RF_SPACE[1]),
            )
        importance_parts[direction] = rf_ref.feature_importances_
    importance = pd.DataFrame(importance_parts, index=FEATURES)
    test_start = test["hour"].min() if not test.empty else pd.NaT
    test_end = test["hour"].max() if not test.empty else pd.NaT
    return {
        "train": train,
        "test": test,
        "lag_scaler": lag_scaler,
        "full_scaler": full_scaler,
        "test_start": test_start,
        "test_end": test_end,
        "test_hours": int(test["hour"].nunique()) if not test.empty else 0,
        "models": models,
        "full_models": full_models,
        "deployment": deployment,
        "full_n_fit": full_n_fit,
        "configs": configs,
        "metrics": metrics_df,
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
def _hour_ranges(hours: list[int]) -> str:
    if not hours:
        return "—"
    chunks, start, prev = [], hours[0], hours[0]
    for hour in hours[1:]:
        if hour == prev + 1:
            prev = hour
            continue
        chunks.append(f"{start:02d}" if start == prev else f"{start:02d}–{prev:02d}")
        start = prev = hour
    chunks.append(f"{start:02d}" if start == prev else f"{start:02d}–{prev:02d}")
    return ", ".join(chunks)


def build_stats(clean: pd.DataFrame) -> dict:
    df = clean.copy()
    df["jam"] = df["period_start"].dt.hour
    df["hari"] = df["period_start"].dt.dayofweek
    df["akhir_pekan"] = (df["hari"] >= 5).astype(int)
    n_days = int(df["period_start"].dt.date.nunique())
    min_n = max(1, min(8, int(np.ceil(n_days * 0.4)))) if n_days else 1
    if df.empty:
        return {
            "hourly": pd.DataFrame(index=range(24), columns=DIRECTIONS, dtype=float),
            "hourly_n": pd.DataFrame(0, index=range(24), columns=DIRECTIONS),
            "heat": pd.DataFrame(index=range(7), columns=range(24), dtype=float),
            "heat_n": pd.DataFrame(0, index=range(7), columns=range(24)),
            "segments": [],
            "overall": [],
            "jenuh_rows": 0,
            "total_rows": 0,
            "hour_counts": {},
            "missing_label": _hour_ranges(list(range(24))),
            "min_n": min_n,
            "n_days": 0,
        }

    hourly = (
        df.pivot_table(index="jam", columns="direction", values="dj", aggfunc="mean")
        .reindex(index=range(24), columns=DIRECTIONS)
        .round(3)
    )
    hourly_n = (
        df.pivot_table(index="jam", columns="direction", values="dj", aggfunc="count")
        .reindex(index=range(24), columns=DIRECTIONS)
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
            if g.empty:
                continue
            seg_min = min(min_n, max(1, int(g["count"].max())))
            g = g[g["count"] >= seg_min]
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
    hour_counts = df.groupby("jam").size().to_dict()
    missing_hours = [h for h in range(24) if hour_counts.get(h, 0) == 0]
    return {
        "hourly": hourly,
        "hourly_n": hourly_n,
        "heat": heat,
        "heat_n": heat_n,
        "segments": segments,
        "overall": overall,
        "jenuh_rows": int((df["dj"] >= THRESHOLD).sum()),
        "total_rows": int(len(df)),
        "hour_counts": hour_counts,
        "missing_label": _hour_ranges(missing_hours),
        "min_n": min_n,
        "n_days": n_days,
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


def fig_heatmap(stats: dict) -> go.Figure:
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


def fig_hourly(stats: dict, selected: str | None = None) -> go.Figure:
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
        annotation_position="top left",
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(24)),
        ticktext=[f"{h:02d}" for h in range(24)],
        title_text="Jam (WIB)",
        title_font=dict(color=MUTED, size=12),
    )
    fig.update_yaxes(range=[0, 1], title_text="Rata-rata DJ", title_font=dict(color=MUTED, size=12))
    return style_fig(fig, 310, dict(l=48, r=16, t=38, b=44))


def fig_validation(bundle: dict, direction: str, model: str) -> go.Figure:
    """Satu grafik aktual vs prediksi untuk arah & model terpilih."""
    part = bundle["test"][bundle["test"]["direction"] == direction].sort_values("hour")
    pred = bundle["predictions"].get((direction, model, "test"))
    fig = go.Figure()
    if part.empty or pred is None:
        fig.update_layout(title=f"{direction} · {MODEL_LABELS.get(model, model)}")
        return style_fig(fig, 260, dict(l=48, r=16, t=44, b=36))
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
    color = AMBER if model == "RandomForest" else MINT
    fig.add_trace(
        go.Scatter(
            x=part["hour"],
            y=pred,
            mode="lines",
            name=MODEL_LABELS.get(model, model),
            line=dict(color=color, width=2.4),
        )
    )
    fig.add_hline(y=THRESHOLD, line=dict(color=ROSE, width=1.2, dash="dot"))
    fig.update_layout(
        title=f"{direction.replace('Arah_', 'Arah ')} · {MODEL_LABELS.get(model, model)} · data uji 20% per strata"
    )
    fig.update_yaxes(range=[0, 1], title_text="DJ", title_font=dict(color=MUTED, size=12))
    return style_fig(fig, 300, dict(l=48, r=16, t=44, b=36))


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
    tanggal = f"{selected_date.day} {BULAN[selected_date.month - 1]} {selected_date.year}"
    st.markdown(
        f"""
        <div class="result">
          <div class="result-head">
            <div>
              <div class="result-label">DJ prediksi</div>
              <div class="result-value" style="color:{color}">{dj:.3f}</div>
              <div class="result-sub">{direction} · {selected_date.day} {BULAN_SINGKAT[selected_date.month - 1]} {selected_date.year} · {day_name} · {int(hour):02d}:00 WIB</div>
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
            {direction} pada {day_name}, {tanggal}, jam {int(hour):02d}:00 WIB diprediksi memiliki DJ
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


def prediction_context(selected_date: date) -> tuple[str, str]:
    """Nama hari + peringatan pola; tanggal tetap bukan fitur model."""
    day_name = DAY_NAMES[selected_date.weekday()]
    if selected_date in HOLIDAYS:
        note = (
            f"Tanggal merah/libur — {HOLIDAYS[selected_date]}. "
            "Pola berisiko beda, keyakinan rendah."
        )
    elif selected_date.weekday() >= 5:
        note = "Akhir pekan — pola berisiko beda, keyakinan lebih rendah."
    else:
        note = ""
    return day_name, note


def render_detail(stats: dict, range_label: str) -> None:
    segments = stats["segments"]
    if not segments:
        st.info(
            "Belum cukup observasi pada rentang tanggal ini untuk membaca jendela jam efektif. "
            "Perlebar filter tanggal atau pilih rentang yang memuat hari kerja dan akhir pekan."
        )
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
            Dihitung dari {stats['n_days']} hari pada filter {range_label}. Jendela jam adalah
            jam-jam yang rata-rata DJ-nya berada dalam 0,12 dari puncak; ambang sampel per jam
            menyesuaikan panjang rentang (maksimal 8 sampel). Di luar jendela ini nilai DJ umumnya
            rendah sehingga prediksi kurang informatif.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def daily_rows(clean: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan rata-rata DJ per tanggal pada rentang filter aktif."""
    if clean.empty:
        return pd.DataFrame(columns=["Tanggal", "Hari", *DIRECTIONS, "Sampel"])
    part = clean.copy()
    part["tanggal"] = part["period_start"].dt.date
    part["jam"] = part["period_start"].dt.hour
    pivot = part.pivot_table(
        index="tanggal", columns="direction", values="dj", aggfunc="mean"
    ).reindex(columns=DIRECTIONS)
    samples = part.groupby("tanggal").size()
    rows = []
    for day, values in pivot.iterrows():
        rows.append(
            {
                "Tanggal": day.strftime("%d/%m/%Y"),
                "Hari": DAY_NAMES[day.weekday()],
                "Arah_Cawang": round(float(values.get("Arah_Cawang", np.nan)), 3),
                "Arah_Slipi": round(float(values.get("Arah_Slipi", np.nan)), 3),
                "Sampel": int(samples.get(day, 0)),
            }
        )
    return pd.DataFrame(rows)


def best_model_by_direction(uji: pd.DataFrame) -> dict[str, str]:
    """Pilih model dengan R² uji tertinggi per arah (tie-break RMSE lalu MAE)."""
    best = {}
    for direction in DIRECTIONS:
        part = uji[uji["Arah"] == direction].copy()
        if part.empty:
            continue
        part = part.sort_values(
            ["R²", "RMSE", "MAE"], ascending=[False, True, True]
        )
        best[direction] = str(part.iloc[0]["Model"])
    return best


def model_table_html(uji: pd.DataFrame, direction: str, best: str | None) -> str:
    part = uji[uji["Arah"] == direction].copy()
    part = part.sort_values(["R²", "RMSE", "MAE"], ascending=[False, True, True])
    rows = []
    for _, row in part.iterrows():
        name = row["Model"]
        cls = "best" if name == best else ""
        tag = '<span class="tag">Terbaik</span>' if name == best else ""
        rows.append(
            f'<tr class="{cls}"><td>{MODEL_LABELS.get(name, name)}{tag}</td>'
            f'<td>{row["R²"]:.3f}</td><td>{row["MAE"]:.3f}</td>'
            f'<td>{row["RMSE"]:.3f}</td><td>{row["MAPE"]:.1f}%</td></tr>'
        )
    return (
        f'<div class="model-card"><h5>{direction.replace("Arah_", "Arah ")} · data uji</h5>'
        '<table class="model-table"><thead><tr>'
        '<th>Model</th><th>R²</th><th>MAE</th><th>RMSE</th><th>MAPE</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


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
    data_start = counts["periode_awal"].date()
    data_end = counts["periode_akhir"].date()
    all_hours = set(clean["period_start"].dt.hour)

    rail, dash = st.columns([0.9, 2.5], gap="large")

    # ---------------- Rail: konsol prediksi ----------------
    with rail:
        st.markdown(
            '<div class="rail-head"><div class="rail-title">Prediksi DJ</div></div>'
            '<div class="rail-note">Masukkan tanggal prediksi, arah, jam, dan DJ satu jam sebelumnya. '
            "Model terbaik per arah (R² validasi) dilatih otomatis dari dataset terbaru.</div>",
            unsafe_allow_html=True,
        )
        future_start = data_end + timedelta(days=1)
        with st.form("main_prediction_form", clear_on_submit=False):
            prediction_date = st.date_input(
                "Tanggal Prediksi",
                value=future_start,
                min_value=future_start,
                format="DD/MM/YYYY",
                help="Pilih tanggal masa depan setelah periode data historis.",
            )
            prediction_day_name, prediction_note = prediction_context(prediction_date)
            st.markdown(
                f'<div class="small-note" style="margin:-4px 0 10px">'
                f'Hari prediksi: <b>{prediction_day_name}</b>'
                f'{f"<br>{prediction_note}" if prediction_note else ""}'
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
            dep_name = bundle["deployment"].get(direction, "RandomForest")
            dep_cfg = bundle["configs"].get((direction, dep_name), {})
            scaled_features = features[FEATURES].copy()
            scaled_features[SCALE_COLS] = bundle["full_scaler"].transform(
                scaled_features[SCALE_COLS]
            )
            pred = predict_model(
                dep_name,
                bundle["full_models"][direction],
                scaled_features,
                dep_cfg,
                n_fit=bundle["full_n_fit"].get(direction, 0),
            )
            dj = float(np.clip(pred[0], 0, 1))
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
            if result["hour"] not in all_hours:
                st.markdown(
                    '<div class="small-note">Catatan: belum ada observasi historis pada jam ini, '
                    "sehingga prediksi bertumpu pada pola fitur model.</div>",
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
        head_col, filter_col = st.columns([2.15, 1.35], gap="large", vertical_alignment="bottom")
        with filter_col:
            st.markdown(
                '<div class="filter-label">Filter tanggal historis</div>',
                unsafe_allow_html=True,
            )
            hist_range = st.date_input(
                "Filter tanggal historis",
                value=(data_start, data_end),
                min_value=data_start,
                max_value=data_end,
                format="DD/MM/YYYY",
                label_visibility="collapsed",
                key="hist_range",
                help="Rentang ini memfilter peta jam × hari, profil per jam, jendela efektif, dan tiles statistik.",
            )
        if isinstance(hist_range, (tuple, list)):
            if len(hist_range) == 2:
                f_start, f_end = hist_range
            elif len(hist_range) == 1:
                f_start = f_end = hist_range[0]
            else:
                f_start, f_end = data_start, data_end
        else:
            f_start = f_end = hist_range
        if not isinstance(f_start, date):
            f_start, f_end = data_start, data_end
        if f_start > f_end:
            f_start, f_end = f_end, f_start

        dates_only = clean["period_start"].dt.date
        filter_clean = clean.loc[(dates_only >= f_start) & (dates_only <= f_end)].copy()
        stats = build_stats(filter_clean)
        start_lbl = f"{f_start.day} {BULAN_SINGKAT[f_start.month - 1]} {f_start.year}"
        end_lbl = f"{f_end.day} {BULAN_SINGKAT[f_end.month - 1]} {f_end.year}"
        range_label = start_lbl if f_start == f_end else f"{start_lbl} – {end_lbl}"
        with filter_col:
            st.markdown(
                f'<div class="filter-chip"><span class="dot" style="background:{AMBER}"></span>'
                f'{len(filter_clean)} observasi · {stats["n_days"]} hari</div>',
                unsafe_allow_html=True,
            )
        with head_col:
            st.markdown(
                '<div class="dash-head"><div>'
                '<h2 class="dash-title">Kapan kemacetan terjadi?</h2>'
                f'<p class="dash-caption">Menampilkan <b>{range_label}</b>. '
                "Jam efektif berarti rata-rata Derajat Kejenuhan mendekati puncak; "
                "prediksi paling berguna di jendela itu. Ubah filter tanggal untuk "
                "membaca periode lain.</p>"
                "</div></div>",
                unsafe_allow_html=True,
            )

        if filter_clean.empty:
            st.warning(
                f"Tidak ada observasi pada rentang {range_label}. "
                "Pilih rentang tanggal lain yang memuat data historis."
            )

        def window_tile(label: str, segments: list[dict]) -> str:
            if not segments:
                return stat_tile(label, "—", "Sampel belum cukup pada rentang ini")
            seg = max(segments, key=lambda s: s["peak_dj"])
            return stat_tile(
                label,
                f"{seg['start']:02d}:00–{seg['end']:02d}:00",
                f"Puncak {seg['peak_hour']:02d}:00 · {seg['direction'].replace('Arah_', 'Arah ')} · DJ {seg['peak_dj']:.3f}",
            )

        seg_weekday = [s for s in stats["segments"] if s["pekan"] == "Hari kerja"]
        seg_weekend = [s for s in stats["segments"] if s["pekan"] == "Akhir pekan"]
        total_rows = stats["total_rows"]
        jenuh_pct = (stats["jenuh_rows"] / total_rows * 100) if total_rows else 0.0
        tiles = "".join(
            [
                window_tile("Jendela hari kerja", seg_weekday),
                window_tile("Jendela akhir pekan", seg_weekend),
                stat_tile(
                    "Jam tergolong Jenuh",
                    f"{stats['jenuh_rows']} / {total_rows}",
                    f"{jenuh_pct:.1f}% observasi mencapai DJ ≥ 0,85",
                ),
                stat_tile(
                    "Jam tanpa data",
                    stats["missing_label"],
                    "Tidak ada observasi pada jam ini di rentang filter",
                ),
            ]
        )
        st.markdown(f'<div class="tiles">{tiles}</div>', unsafe_allow_html=True)

        tabs = st.tabs(
            ["Peta jam × hari", "Profil per jam", "Jendela efektif", "Model & validasi"]
        )

        with tabs[0]:
            if filter_clean.empty:
                st.info("Peta membutuhkan minimal satu hari berisi observasi pada rentang filter.")
            else:
                st.plotly_chart(
                    fig_heatmap(stats),
                    use_container_width=True,
                    theme=None,
                    config={"displayModeBar": False},
                )
                st.markdown(
                    '<div class="small-note">Warna gelap = rata-rata DJ rendah, kuning–merah = '
                    f'tinggi. Rentang filter: <b>{range_label}</b>. '
                    "Baris Sabtu–Minggu dibingkai karena polanya berbeda dari hari kerja.</div>",
                    unsafe_allow_html=True,
                )

        with tabs[1]:
            if filter_clean.empty:
                st.info("Profil per jam membutuhkan observasi pada rentang filter.")
            else:
                selected = st.radio(
                    "Sorot arah",
                    ["Kedua arah", *DIRECTIONS],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="hourly_focus",
                )
                st.plotly_chart(
                    fig_hourly(stats, None if selected == "Kedua arah" else selected),
                    use_container_width=True,
                    theme=None,
                    config={"displayModeBar": False},
                )
                hour_rows = []
                for hour in range(24):
                    count = (
                        int(stats["hourly_n"].loc[hour].max())
                        if hour in stats["hourly_n"].index
                        else 0
                    )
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
                with st.expander(f"Rincian harian pada filter · {stats['n_days']} hari"):
                    st.dataframe(
                        daily_rows(filter_clean),
                        hide_index=True,
                        use_container_width=True,
                    )

        with tabs[2]:
            render_detail(stats, range_label)

        with tabs[3]:
            bundle = train_bundle(model_df)
            metrics = bundle["metrics"]
            uji = metrics[metrics["Data"] == "Uji"].copy()
            best_models = best_model_by_direction(uji)
            pivot_cols = []
            for direction in DIRECTIONS:
                model_name = best_models.get(direction)
                if not model_name:
                    continue
                row = uji[(uji["Arah"] == direction) & (uji["Model"] == model_name)]
                if row.empty:
                    continue
                r = row.iloc[0]
                pivot_cols.append(
                    stat_tile(
                        f"{direction.replace('Arah_', 'Arah ')} · terbaik",
                        f"R² {r['R²']:.3f}",
                        f"{MODEL_LABELS.get(model_name, model_name)} · MAE {r['MAE']:.3f} · RMSE {r['RMSE']:.3f}",
                    )
                )
            dep_pairs = [
                (d.replace("Arah_", ""), bundle["deployment"].get(d, "RandomForest"))
                for d in DIRECTIONS
            ]
            dep_short = " / ".join(
                list(dict.fromkeys(MODEL_LABELS.get(name, name).replace("Random Forest", "RF") for _, name in dep_pairs))
            )
            dep_txt = " / ".join(MODEL_LABELS.get(name, name) for _, name in dep_pairs)
            test_start, test_end = bundle["test_start"], bundle["test_end"]
            test_range = (
                f"{test_start.day} {BULAN_SINGKAT[test_start.month - 1]} – "
                f"{test_end.day} {BULAN_SINGKAT[test_end.month - 1]} {test_end.year}"
                if pd.notna(test_start) and pd.notna(test_end)
                else "—"
            )
            pivot_cols.append(
                stat_tile(
                    "Latih / uji (baris)",
                    f"{len(bundle['train'])} / {len(bundle['test'])}",
                    f"Baris fitur per arah · uji {bundle['test_hours']} jam · {test_range}",
                )
            )
            pivot_cols.append(
                stat_tile(
                    "Model saat ini (uji)",
                    dep_short,
                    dep_txt + " · dipilih dari R² uji",
                )
            )
            st.markdown(f'<div class="tiles">{"".join(pivot_cols)}</div>', unsafe_allow_html=True)
            st.caption(
                f"Split 80/20 per arah, stratified per akhir pekan: 20% jam terakhir di tiap strata "
                f"menjadi data uji ({bundle['test_hours']} jam, {test_range}). "
                "Tabel diurutkan berdasarkan R² uji; model dengan R² tertinggi per arah dipakai untuk prediksi."
            )
            table_html = "".join(
                model_table_html(uji, direction, best_models.get(direction))
                for direction in DIRECTIONS
            )
            st.markdown(f'<div class="model-grid">{table_html}</div>', unsafe_allow_html=True)

            col_dir, col_model = st.columns(2)
            with col_dir:
                val_dir = st.selectbox("Arah validasi", DIRECTIONS, key="val_dir")
            with col_model:
                default_val_model = best_models.get(val_dir, MODEL_NAMES[0])
                val_model = st.selectbox(
                    "Model validasi",
                    MODEL_NAMES,
                    index=MODEL_NAMES.index(default_val_model)
                    if default_val_model in MODEL_NAMES
                    else 0,
                    format_func=lambda m: MODEL_LABELS.get(m, m),
                    key="val_model",
                )
            st.plotly_chart(
                fig_validation(bundle, val_dir, val_model),
                use_container_width=True,
                theme=None,
                config={"displayModeBar": False},
            )
            st.caption(
                "Kurva membandingkan DJ aktual dan prediksi model terpilih pada data uji (20% jam per strata)."
            )
            st.plotly_chart(
                fig_importance(bundle),
                use_container_width=True,
                theme=None,
                config={"displayModeBar": False},
            )
            st.caption("Kepentingan fitur model Random Forest per arah (acuan interpretasi fitur).")
            with st.expander("Hyperparameter & skor cross-validation"):
                pick = st.selectbox(
                    "Pilih arah & model",
                    [f"{d}|{m}" for d in DIRECTIONS for m in MODEL_NAMES],
                    format_func=lambda s: f"{s.split('|')[0].replace('Arah_', 'Arah ')} · {MODEL_LABELS.get(s.split('|')[1], s.split('|')[1])}",
                    key="tuning_pick",
                )
                pick_dir, pick_model = pick.split("|")
                cfg = bundle["configs"].get((pick_dir, pick_model))
                if cfg is not None:
                    st.markdown(
                        f"**{pick_dir}** · {MODEL_LABELS.get(pick_model, pick_model)} — konfigurasi terpilih: "
                        f"`{cfg}`"
                    )
                    st.dataframe(
                        bundle["trials"][(pick_dir, pick_model)].round(3),
                        hide_index=True,
                        use_container_width=True,
                    )


if __name__ == "__main__":
    main()
