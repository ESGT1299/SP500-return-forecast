# 09_deploy_streamlit.py

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib           import Path

# ─────────── Paths & Model Loading ───────────
BASE       = Path(__file__).resolve().parent.parent
models_dir = BASE/"models"

required_artifacts = (
    "rf_tuned_model.joblib", "xgb_model.json", "ensemble_model.joblib",
    "mlp_improved_model.h5", "lstm_improved_model.h5", "scaler.pkl",
)
missing_artifacts = [name for name in required_artifacts if not (models_dir / name).is_file()]
if missing_artifacts:
    st.title("S&P 500 Next-Day Return Forecast")
    st.info("Baseline mode. The trained model files are unavailable in this checkout.")
    as_of = st.date_input("Data cutoff", pd.Timestamp.today().date())
    cutoff = pd.Timestamp(as_of)

    @st.cache_data(ttl=3600, show_spinner=False)
    def baseline_prices(end):
        downloads = yf.download("^GSPC", start="2010-01-01", end=end,
                                progress=False, threads=False, multi_level_index=False)
        if not downloads.empty:
            return downloads["Close"].dropna()
        local = BASE / "data" / "raw" / "sp500.csv"
        if local.is_file():
            return pd.read_csv(local, index_col="Date", parse_dates=True)["Close"].dropna()
        return pd.Series(dtype=float)

    if cutoff <= pd.Timestamp("2010-01-01"):
        st.error("Choose a cutoff after January 1, 2010.")
        st.stop()
    close = baseline_prices((cutoff + pd.Timedelta(days=1)).strftime("%Y-%m-%d")).sort_index()
    close = close.loc[close.index <= cutoff]
    returns = np.log(close / close.shift(1)).dropna()
    predictions = returns.expanding(min_periods=252).mean().shift(1).dropna()
    if predictions.empty:
        st.error("The baseline needs at least 254 historical closes.")
        st.stop()
    actual = returns.loc[predictions.index]
    st.caption(f"Latest close used: {close.index[-1].date()}. Forecast horizon: one market session.")
    st.line_chart(close)
    st.metric("Expanding-mean forecast", f"{returns.mean():.4%}")
    st.metric("Zero-return forecast", "0.0000%")
    st.metric("Historical expanding-mean MAE", f"{(actual - predictions).abs().mean():.4%}")
    st.metric("Historical zero-baseline MAE", f"{actual.abs().mean():.4%}")
    st.stop()

from ta.momentum import rsi
from ta.trend import macd_diff
import joblib
import xgboost as xgb
from tensorflow.keras.models import load_model

rf        = joblib.load(models_dir/"rf_tuned_model.joblib")
xgb_m     = xgb.XGBRegressor(); xgb_m.load_model(str(models_dir/"xgb_model.json"))
ensemble  = joblib.load(models_dir/"ensemble_model.joblib")
mlp       = load_model(models_dir/"mlp_improved_model.h5", compile=False)
lstm      = load_model(models_dir/"lstm_improved_model.h5", compile=False)
scaler    = joblib.load(models_dir/"scaler.pkl")

# ─────────── Precomputed Metrics ───────────
HOLD_OUT_MAE = 0.00751  # ≈0.75% log-return error
HOLD_OUT_R2  = 0.095    # explains ~9.5% of variance
WF_MAE_MEAN  = 0.00758
WF_MAE_STD   = 0.00226
WF_R2_MEAN   = 0.099
WF_R2_STD    = 0.045

# Sidebar
st.sidebar.header("📊 Model Performance")
st.sidebar.write(f"**Hold-out MAE**: {HOLD_OUT_MAE:.5f}  _(lower is better)_")
st.sidebar.write(f"**Hold-out R²**:  {HOLD_OUT_R2:.3f}   _(variance explained)_")
st.sidebar.write("---")
st.sidebar.write(f"**WF MAE**: {WF_MAE_MEAN:.5f} ± {WF_MAE_STD:.5f}")
st.sidebar.write(f"**WF R²**:  {WF_R2_MEAN:.3f} ± {WF_R2_STD:.3f}")

# ─────────── Page Title & Date Picker ───────────
st.title("📈 S&P 500 Next-Day Return Forecast")
as_of = st.date_input("Forecast date", pd.Timestamp.today().normalize())

# ─────────── Data Download with Fallback ───────────
start = "2010-01-01"
end = (pd.Timestamp(as_of) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
local_csv = BASE/"data"/"raw"/"sp500.csv"

# 1) Attempt yfinance download (single thread to minimize extra requests)
data = yf.download(
    "^GSPC",
    start=start,
    end=end,
    progress=False,
    threads=False,
    multi_level_index=False,
)

# 2) If it failed or is empty, fall back to the local CSV
if data is None or data.empty:
    st.warning("⚠️ Live download failed or returned empty—loading local CSV instead.")
    data = pd.read_csv(local_csv, index_col="Date", parse_dates=True)
data = data.loc[data.index <= pd.Timestamp(as_of)]

# 3) If still empty, stop
if data.empty:
    st.error("No data available. Check your local CSV at data/raw/sp500.csv.")
    st.stop()


# ─────────── Price Chart ───────────
st.subheader("Historical S&P 500 Close Price")
st.line_chart(data["Close"], height=300)

# ─────────── Feature Engineering ───────────
df = data.copy()
df["return"] = np.log(df["Close"] / df["Close"].shift(1))

# ensure 1-D
close = df["Close"]
if getattr(close, "ndim", 1) > 1:
    close = close.squeeze()

df["rsi"]  = rsi(close, window=14)
df["macd"] = macd_diff(close)
for lag in range(1,6):
    df[f"ret_lag_{lag}"] = df["return"].shift(lag)
df["vol_10"]  = df["return"].rolling(10).std()
df["vol_pct"] = df["Volume"].pct_change()
df = df.dropna()

if df.empty:
    st.error("Not enough data after feature construction.")
    st.stop()

# ─────────── Prepare Latest Feature Vector ───────────
feature_cols = [
    "rsi","macd",
    *[f"ret_lag_{i}" for i in range(1,6)],
    "vol_10","vol_pct"
]

latest = df.iloc[-1]
X_new   = latest[feature_cols].values.reshape(1, -1)

# for LSTM, build the last 10-day window on scaled features
scaled = scaler.transform(df[feature_cols].values)
t      = 10
X_win  = np.array([scaled[-t:]])

# ─────────── Make Predictions ───────────
pred_rf   = rf.predict(X_new)[0]
pred_xgb  = xgb_m.predict(X_new)[0]
pred_mlp  = mlp.predict(scaler.transform(X_new)).flatten()[0]
pred_lstm = lstm.predict(X_win).flatten()[0]
pred_ens  = ensemble.predict([[pred_rf, pred_xgb, pred_mlp, pred_lstm]])[0]

# ─────────── Display Individual Forecasts ───────────
st.subheader("🔮 Individual Model Forecasts")
c1, c2, c3, c4 = st.columns(4)
c1.metric("RandomForest", f"{pred_rf:.4%}")
c2.metric("XGBoost",      f"{pred_xgb:.4%}")
c3.metric("MLP",          f"{pred_mlp:.4%}")
c4.metric("LSTM",         f"{pred_lstm:.4%}")

# ─────────── Display Ensemble Forecast ───────────
st.markdown("---")
st.subheader("🧮 Ensemble Forecast")
st.metric("Next-Day Return", f"{pred_ens:.4%}")

# ─────────── Explanation of Metrics ───────────
st.markdown(
    """
    - **MAE** (Mean Absolute Error): average absolute log-return error (0.0075 = 0.75%).  
    - **R²** (Coefficient of Determination): fraction of variance explained (0 = none, 1 = perfect).
    """
)
