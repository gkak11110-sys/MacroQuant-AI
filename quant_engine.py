import os

# Linux OpenMP 스레드 충돌(무한 대기) 원천 차단 — 반드시 numpy/lightgbm import 전에 설정
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import math
import time
import warnings
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA_DIR, HORIZONS, KST, UNIVERSE
from macro_news import MACRO_CSV_PATH, NEWS_MACRO_JSON, run_macro_news, run_with_timeout, sanitize

warnings.filterwarnings("ignore")

DASHBOARD_JSON = os.path.join(DATA_DIR, "dashboard.json")
LEDGER_JSON = os.path.join(DATA_DIR, "prediction_log.json")

DRIVER_GROUPS = {
    "미장 선행(1D)": ["sox_ret_1d", "nvda_ret_1d", "ixic_ret_1d", "spy_ret_1d", "us_sox_gap_1d"],
    "기술·추세": ["ret_1d", "ret_5d", "ret_20d", "ret_60d", "ma20_gap", "ma60_gap", "ma120_gap", "rsi_14", "bb_pos"],
    "반도체·섹터": ["rs_sox_20d", "rs_spy_20d", "sox_ret_5d", "sox_ret_20d", "nvda_ret_5d", "vol_z20"],
    "거시·금리·환율": [
        "tnx_chg_1d", "tnx_chg_20d", "vix_level", "vix_chg_1d", "vix_chg_5d",
        "dxy_chg_20d", "krw_ret_1d", "krw_chg_20d", "oil_chg_20d",
        "t10y2y", "hy_spread", "cpi_yoy", "unrate",
    ],
}


def download_universe_prices(symbols: list[str]) -> dict[str, pd.DataFrame]:
    result = {}
    batch_size = 15
    total_batches = math.ceil(len(symbols) / batch_size)

    for b_idx, i in enumerate(range(0, len(symbols), batch_size), start=1):
        batch = symbols[i:i + batch_size]
        try:
            raw = run_with_timeout(
                35,
                yf.download,
                batch,
                period="5y",
                auto_adjust=True,
                progress=False,
                group_by="ticker",
                threads=False,
                timeout=15,
            )
            for sym in batch:
                try:
                    sub = raw[sym] if (len(batch) > 1 and isinstance(raw.columns, pd.MultiIndex)) else raw
                    if sub is None or sub.empty or "Close" not in sub.columns:
                        continue
                    df = sub[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]).copy()
                    df.index = pd.to_datetime(df.index).tz_localize(None)
                    if len(df) >= 130:
                        result[sym] = df
                except Exception:
                    continue
            print(f"[주가 수집] 배치 {b_idx}/{total_batches} 완료 (누적 {len(result)}종목)", flush=True)
        except Exception as e:
            print(f"[WARN] 배치 {b_idx}/{total_batches} 타임아웃/스킵: {e}", flush=True)
    return result


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_macro_features(macro_df: pd.DataFrame) -> pd.DataFrame:
    mf = pd.DataFrame(index=macro_df.index)

    # 1일 미장·거시 선행 피처 (국장 익일 예측 핵심)
    mf["sox_ret_1d"] = macro_df["sox"].pct_change(1) if "sox" in macro_df else np.nan
    mf["nvda_ret_1d"] = macro_df["nvda"].pct_change(1) if "nvda" in macro_df else np.nan
    mf["ixic_ret_1d"] = macro_df["ixic"].pct_change(1) if "ixic" in macro_df else np.nan
    mf["spy_ret_1d"] = macro_df["spy"].pct_change(1) if "spy" in macro_df else np.nan
    mf["tnx_chg_1d"] = macro_df["tnx"].diff(1) if "tnx" in macro_df else np.nan
    mf["vix_chg_1d"] = macro_df["vix"].diff(1) if "vix" in macro_df else np.nan
    mf["krw_ret_1d"] = macro_df["krw"].pct_change(1) if "krw" in macro_df else np.nan

    # 중·장기 섹터 및 거시 추세 피처
    mf["sox_ret_5d"] = macro_df["sox"].pct_change(5) if "sox" in macro_df else np.nan
    mf["sox_ret_20d"] = macro_df["sox"].pct_change(20) if "sox" in macro_df else np.nan
    mf["nvda_ret_5d"] = macro_df["nvda"].pct_change(5) if "nvda" in macro_df else np.nan
    mf["spy_ret_20d"] = macro_df["spy"].pct_change(20) if "spy" in macro_df else np.nan
    mf["tnx_chg_20d"] = macro_df["tnx"].diff(20) if "tnx" in macro_df else np.nan
    mf["vix_level"] = macro_df["vix"] if "vix" in macro_df else np.nan
    mf["vix_chg_5d"] = macro_df["vix"].diff(5) if "vix" in macro_df else np.nan
    mf["dxy_chg_20d"] = macro_df["dxy"].pct_change(20) if "dxy" in macro_df else np.nan
    mf["krw_chg_20d"] = macro_df["krw"].pct_change(20) if "krw" in macro_df else np.nan
    mf["oil_chg_20d"] = macro_df["oil"].pct_change(20) if "oil" in macro_df else np.nan

    for col in ["t10y2y", "hy_spread", "cpi_yoy", "unrate"]:
        mf[col] = macro_df[col] if col in macro_df else np.nan

    return mf.replace([np.inf, -np.inf], np.nan)


def build_features(df: pd.DataFrame, macro_feat_df: pd.DataFrame, market: str) -> pd.DataFrame:
    c = df["Close"]
    v = df["Volume"].replace(0, np.nan)
    f = pd.DataFrame(index=df.index)

    # 1) 종목 자체 기술적·변동성 피처
    f["ret_1d"] = c.pct_change(1)
    f["ret_5d"] = c.pct_change(5)
    f["ret_20d"] = c.pct_change(20)
    f["ret_60d"] = c.pct_change(60)
    f["ma20_gap"] = c / c.rolling(20).mean() - 1.0
    f["ma60_gap"] = c / c.rolling(60).mean() - 1.0
    f["ma120_gap"] = c / c.rolling(120).mean() - 1.0
    f["vol_20d"] = f["ret_1d"].rolling(20).std()
    f["rsi_14"] = (compute_rsi(c, 14) - 50.0) / 50.0
    std20 = c.rolling(20).std().replace(0, np.nan)
    f["bb_pos"] = (c - c.rolling(20).mean()) / (2.0 * std20)
    f["vol_z20"] = (v - v.rolling(20).mean()) / v.rolling(20).std().replace(0, np.nan)

    # 2) 미장·거시 정렬
    # 동일 날짜 t의 미장 종가(한국시간 t+1 06:00 마감)가 국장 t+1 개장 전 선행변수로 작용
    m = macro_feat_df.reindex(df.index, method="ffill").copy()

    # 국장 휴장일 직후(미장만 먼저 개장·마감한 경우) 최신 미장 마감 행을 추론 행에 반영
    if market == "KR" and not macro_feat_df.empty and macro_feat_df.index[-1] > df.index[-1]:
        m.iloc[-1] = macro_feat_df.iloc[-1]

    for col in [
        "sox_ret_1d", "nvda_ret_1d", "ixic_ret_1d", "spy_ret_1d",
        "sox_ret_5d", "sox_ret_20d", "nvda_ret_5d",
        "tnx_chg_1d", "tnx_chg_20d", "vix_level", "vix_chg_1d", "vix_chg_5d",
        "dxy_chg_20d", "krw_ret_1d", "krw_chg_20d", "oil_chg_20d",
        "t10y2y", "hy_spread", "cpi_yoy", "unrate",
    ]:
        f[col] = m[col] if col in m else np.nan

    # 미장 반도체 1일 수익률 vs 직전 종가 수익률 괴리 (갭상승·키맞추기 압력)
    f["us_sox_gap_1d"] = f["sox_ret_1d"] - f["ret_1d"]
    f["rs_sox_20d"] = f["ret_20d"] - f["sox_ret_20d"]
    f["rs_spy_20d"] = f["ret_20d"] - (m["spy_ret_20d"] if "spy_ret_20d" in m else 0.0)

    return f.replace([np.inf, -np.inf], np.nan)


def make_lgbm(n_estimators: int = 50):
    return lgb.LGBMRegressor(
        n_estimators
