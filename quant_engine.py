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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA_DIR, HORIZONS, KST, UNIVERSE
from macro_news import MACRO_CSV_PATH, NEWS_MACRO_JSON, run_macro_news, run_with_timeout, sanitize

warnings.filterwarnings("ignore")

DASHBOARD_JSON = os.path.join(DATA_DIR, "dashboard.json")
LEDGER_JSON = os.path.join(DATA_DIR, "prediction_log.json")

CONF_HI = 0.58
CONF_LO = 0.42

DRIVER_GROUPS = {
    "미장 선행(1D)": ["sox_ret_1d", "nvda_ret_1d", "ixic_ret_1d", "us_sox_gap_1d", "ewy_ret_1d", "kr_ewy_gap_1d"],
    "단기 수급·캔들": ["ret_1d", "ret_3d", "ma5_gap", "intraday_ret", "hl_pos", "rsi_14", "bb_pos", "vol_z20", "vol_20d"],
    "중장기 추세": ["ret_5d", "ret_20d", "ret_60d", "ma20_gap", "ma60_gap", "ma120_gap", "vol_60d"],
    "반도체·섹터": ["sox_ret_5d", "sox_ret_20d", "sox_ret_60d", "nvda_ret_5d", "rs_sox_5d", "rs_spy_5d", "rs_sox_20d", "rs_spy_20d"],
    "거시·금리·환율": [
        "tnx_level", "tnx_chg_1d", "tnx_chg_5d", "tnx_chg_20d",
        "vix_level", "vix_chg_1d", "vix_chg_5d",
        "dxy_chg_5d", "dxy_chg_20d", "krw_ret_1d", "krw_chg_5d", "krw_chg_20d",
        "ewy_ret_5d", "oil_chg_20d", "t10y2y", "hy_spread", "cpi_yoy", "unrate",
    ],
}

HORIZON_FEATURES = {
    "day1": [
        "ret_1d", "ret_3d", "ma5_gap", "intraday_ret", "hl_pos",
        "rsi_14", "bb_pos", "vol_z20", "vol_20d",
        "sox_ret_1d", "nvda_ret_1d", "ixic_ret_1d", "us_sox_gap_1d",
        "tnx_chg_1d", "vix_chg_1d",
    ],
    "short": [
        "ret_1d", "ret_5d", "ret_20d", "ma5_gap", "ma20_gap",
        "rsi_14", "bb_pos", "vol_20d", "vol_z20",
        "sox_ret_1d", "sox_ret_5d", "nvda_ret_5d", "rs_sox_5d", "rs_spy_5d",
        "vix_level", "vix_chg_5d", "tnx_chg_5d",
    ],
    "mid": [
        "ret_5d", "ret_20d", "ret_60d", "ma20_gap", "ma60_gap", "rsi_14", "vol_20d",
        "sox_ret_20d", "rs_sox_20d", "rs_spy_20d",
        "tnx_chg_20d", "vix_level", "dxy_chg_20d", "krw_chg_20d", "oil_chg_20d",
        "t10y2y", "hy_spread",
    ],
    "long": [
        "ret_20d", "ret_60d", "ma60_gap", "ma120_gap", "vol_60d",
        "sox_ret_20d", "sox_ret_60d", "rs_sox_20d", "rs_spy_20d",
        "tnx_level", "tnx_chg_20d", "vix_level", "dxy_chg_20d", "krw_chg_20d",
        "t10y2y", "hy_spread", "cpi_yoy", "unrate",
    ],
}

HORIZON_MODEL_CFG = {
    "day1": {"n_est": 35, "max_depth": 2, "num_leaves": 4, "min_child": 28, "reg_lambda": 5.0, "ridge_alpha": 40.0, "clf_C": 0.15, "gbm_w": 0.40},
    "short": {"n_est": 45, "max_depth": 3, "num_leaves": 6, "min_child": 22, "reg_lambda": 3.0, "ridge_alpha": 25.0, "clf_C": 0.25, "gbm_w": 0.50},
    "mid": {"n_est": 45, "max_depth": 3, "num_leaves": 7, "min_child": 18, "reg_lambda": 1.5, "ridge_alpha": 15.0, "clf_C": 0.40, "gbm_w": 0.55},
    "long": {"n_est": 45, "max_depth": 3, "num_leaves": 7, "min_child": 18, "reg_lambda": 1.5, "ridge_alpha": 15.0, "clf_C": 0.50, "gbm_w": 0.60},
}


def get_horizon_features(h_key: str, market: str) -> list[str]:
    base = list(HORIZON_FEATURES.get(h_key, HORIZON_FEATURES["mid"]))
    if h_key == "day1":
        if market == "KR":
            base.extend(["krw_ret_1d", "ewy_ret_1d", "kr_ewy_gap_1d"])
        else:
            base.append("dxy_chg_5d")
    elif h_key == "short":
        if market == "KR":
            base.extend(["krw_chg_5d", "ewy_ret_5d"])
        else:
            base.append("dxy_chg_5d")
    return base


def compute_dir_weights(y_reg_vals: np.ndarray, h_days: int) -> np.ndarray:
    """보합 노이즈(|ret| < dead-zone) 가중치를 0.2로 낮추고, 추세 구간에 가중치 부여."""
    abs_y = np.abs(y_reg_vals)
    med = float(np.median(abs_y)) if len(abs_y) else 0.01
    med = max(med, 0.003)
    dz = max(0.0025 if h_days == 1 else 0.005, med * 0.35)
    scale = np.clip(abs_y / med, 0.5, 2.0)
    weights = np.where(abs_y < dz, 0.20, scale)
    return weights / max(float(np.mean(weights)), 1e-6)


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

    mf["sox_ret_1d"] = macro_df["sox"].pct_change(1) if "sox" in macro_df else np.nan
    mf["nvda_ret_1d"] = macro_df["nvda"].pct_change(1) if "nvda" in macro_df else np.nan
    mf["ixic_ret_1d"] = macro_df["ixic"].pct_change(1) if "ixic" in macro_df else np.nan
    mf["ewy_ret_1d"] = macro_df["ewy"].pct_change(1) if "ewy" in macro_df else np.nan
    mf["tnx_chg_1d"] = macro_df["tnx"].diff(1) if "tnx" in macro_df else np.nan
    mf["vix_chg_1d"] = macro_df["vix"].diff(1) if "vix" in macro_df else np.nan
    mf["krw_ret_1d"] = macro_df["krw"].pct_change(1) if "krw" in macro_df else np.nan

    mf["sox_ret_5d"] = macro_df["sox"].pct_change(5) if "sox" in macro_df else np.nan
    mf["nvda_ret_5d"] = macro_df["nvda"].pct_change(5) if "nvda" in macro_df else np.nan
    mf["spy_ret_5d"] = macro_df["spy"].pct_change(5) if "spy" in macro_df else np.nan
    mf["ewy_ret_5d"] = macro_df["ewy"].pct_change(5) if "ewy" in macro_df else np.nan
    mf["tnx_chg_5d"] = macro_df["tnx"].diff(5) if "tnx" in macro_df else np.nan
    mf["vix_chg_5d"] = macro_df["vix"].diff(5) if "vix" in macro_df else np.nan
    mf["dxy_chg_5d"] = macro_df["dxy"].pct_change(5) if "dxy" in macro_df else np.nan
    mf["krw_chg_5d"] = macro_df["krw"].pct_change(5) if "krw" in macro_df else np.nan

    mf["sox_ret_20d"] = macro_df["sox"].pct_change(20) if "sox" in macro_df else np.nan
    mf["sox_ret_60d"] = macro_df["sox"].pct_change(60) if "sox" in macro_df else np.nan
    mf["spy_ret_20d"] = macro_df["spy"].pct_change(20) if "spy" in macro_df else np.nan
    mf["tnx_level"] = macro_df["tnx"] if "tnx" in macro_df else np.nan
    mf["tnx_chg_20d"] = macro_df["tnx"].diff(20) if "tnx" in macro_df else np.nan
    mf["vix_level"] = macro_df["vix"] if "vix" in macro_df else np.nan
    mf["dxy_chg_20d"] = macro_df["dxy"].pct_change(20) if "dxy" in macro_df else np.nan
    mf["krw_chg_20d"] = macro_df["krw"].pct_change(20) if "krw" in macro_df else np.nan
    mf["oil_chg_20d"] = macro_df["oil"].pct_change(20) if "oil" in macro_df else np.nan

    for col in ["t10y2y", "hy_spread", "cpi_yoy", "unrate"]:
        mf[col] = macro_df[col] if col in macro_df else np.nan

    return mf.replace([np.inf, -np.inf], np.nan)


def build_features(df: pd.DataFrame, macro_feat_df: pd.DataFrame, market: str) -> pd.DataFrame:
    o = df["Open"]
    h = df["High"]
    l = df["Low"]
    c = df["Close"]
    v = df["Volume"].replace(0, np.nan)
    f = pd.DataFrame(index=df.index)

    f["ret_1d"] = c.pct_change(1)
    f["ret_3d"] = c.pct_change(3)
    f["ret_5d"] = c.pct_change(5)
    f["ret_20d"] = c.pct_change(20)
    f["ret_60d"] = c.pct_change(60)

    f["intraday_ret"] = (c - o) / o.replace(0, np.nan)
    hl_range = (h - l).replace(0, np.nan)
    f["hl_pos"] = ((c - l) / hl_range).clip(0.0, 1.0) - 0.5

    f["ma5_gap"] = c / c.rolling(5).mean() - 1.0
    f["ma20_gap"] = c / c.rolling(20).mean() - 1.0
    f["ma60_gap"] = c / c.rolling(60).mean() - 1.0
    f["ma120_gap"] = c / c.rolling(120).mean() - 1.0

    f["vol_20d"] = f["ret_1d"].rolling(20).std()
    f["vol_60d"] = f["ret_1d"].rolling(60).std()
    f["rsi_14"] = (compute_rsi(c, 14) - 50.0) / 50.0
    std20 = c.rolling(20).std().replace(0, np.nan)
    f["bb_pos"] = (c - c.rolling(20).mean()) / (2.0 * std20)
    f["vol_z20"] = (v - v.rolling(20).mean()) / v.rolling(20).std().replace(0, np.nan)

    m = macro_feat_df.reindex(df.index, method="ffill").copy()
    if market == "KR" and not macro_feat_df.empty and macro_feat_df.index[-1] > df.index[-1]:
        m.iloc[-1] = macro_feat_df.iloc[-1]

    for col in [
        "sox_ret_1d", "nvda_ret_1d", "ixic_ret_1d", "ewy_ret_1d", "ewy_ret_5d",
        "sox_ret_5d", "sox_ret_20d", "sox_ret_60d", "nvda_ret_5d",
        "tnx_level", "tnx_chg_1d", "tnx_chg_5d", "tnx_chg_20d",
        "vix_level", "vix_chg_1d", "vix_chg_5d",
        "dxy_chg_5d", "dxy_chg_20d", "krw_ret_1d", "krw_chg_5d", "krw_chg_20d",
        "oil_chg_20d", "t10y2y", "hy_spread", "cpi_yoy", "unrate",
    ]:
        f[col] = m[col] if col in m else np.nan

    f["us_sox_gap_1d"] = f["sox_ret_1d"] - f["ret_1d"]
    f["kr_ewy_gap_1d"] = f["ewy_ret_1d"] - f["ret_1d"]
    f["rs_sox_5d"] = f["ret_5d"] - f["sox_ret_5d"]
    f["rs_spy_5d"] = f["ret_5d"] - (m["spy_ret_5d"] if "spy_ret_5d" in m else 0.0)
    f["rs_sox_20d"] = f["ret_20d"] - f["sox_ret_20d"]
    f["rs_spy_20d"] = f["ret_20d"] - (m["spy_ret_20d"] if "spy_ret_20d" in m else 0.0)

    return f.replace([np.inf, -np.inf], np.nan)


def extract_technicals(df: pd.DataFrame, feat_df: pd.DataFrame, cur_price: float, digits: int) -> dict:
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"].replace(0, np.nan)

    ma20 = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 and pd.notna(close.rolling(20).mean().iloc[-1]) else cur_price
    sup20 = float(low.tail(20).min()) if low.tail(20).notna().any() else float(close.tail(20).min())
    res20 = float(high.tail(20).max()) if high.tail(20).notna().any() else float(close.tail(20).max())

    rsi_series = compute_rsi(close, 14)
    rsi14 = float(rsi_series.iloc[-1]) if len(rsi_series) and pd.notna(rsi_series.iloc[-1]) else 50.0

    vol_mean20 = vol.rolling(20).mean().iloc[-1] if len(vol) >= 20 else np.nan
    last_vol = vol.iloc[-1] if len(vol) else np.nan
    vol_ratio20 = float(last_vol / vol_mean20) if (pd.notna(last_vol) and pd.notna(vol_mean20) and vol_mean20 > 0) else 1.0

    bb_raw = feat_df["bb_pos"].iloc[-1] if "bb_pos" in feat_df else np.nan
    bb_pos = float(bb_raw) if pd.notna(bb_raw) else 0.0

    gap_raw = feat_df["us_sox_gap_1d"].iloc[-1] if "us_sox_gap_1d" in feat_df else np.nan
    us_sox_gap_pct = float(gap_raw * 100.0) if pd.notna(gap_raw) else 0.0

    return {
        "ma20": round(ma20, digits),
        "sup20": round(sup20, digits),
        "res20": round(res20, digits),
        "rsi14": round(max(0.0, min(100.0, rsi14)), 1),
        "vol_ratio20": round(max(0.0, min(20.0, vol_ratio20)), 2),
        "bb_pos": round(max(-2.5, min(2.5, bb_pos)), 2),
        "us_sox_gap_1d": round(us_sox_gap_pct, 2),
    }


def make_lgbm_reg(cfg: dict, n_est_override: int | None = None):
    return lgb.LGBMRegressor(
        n_estimators=n_est_override or cfg["n_est"],
        max_depth=cfg["max_depth"],
        num_leaves=cfg["num_leaves"],
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=cfg["min_child"],
        reg_lambda=cfg["reg_lambda"],
        force_row_wise=True,
        n_jobs=1,
        random_state=42,
        verbose=-1,
    )


def make_lgbm_clf(cfg: dict, n_est_override: int | None = None):
    return lgb.LGBMClassifier(
        n_estimators=n_est_override or cfg["n_est"],
        max_depth=cfg["max_depth"],
        num_leaves=cfg["num_leaves"],
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=cfg["min_child"],
        reg_lambda=cfg["reg_lambda"],
        force_row_wise=True,
        n_jobs=1,
        random_state=42,
        verbose=-1,
    )


def fit_and_predict_horizon(
    feat_df: pd.DataFrame,
    close: pd.Series,
    h_key: str,
    h_days: int,
    market: str,
) -> dict | None:
    y_all = close.shift(-h_days) / close - 1.0
    warmup_col = "vol_20d" if h_key in ("day1", "short") else "ma60_gap"
    valid_mask = y_all.notna() & feat_df[warmup_col].notna()

    selected_cols = [c for c in get_horizon_features(h_key, market) if c in feat_df.columns]
    if not selected_cols:
        return None

    y_clip = 0.15 if h_days == 1 else (0.28 if h_days <= 5 else 0.45)
    X_train_full = feat_df.loc[valid_mask, selected_cols]
    y_reg_full = y_all.loc[valid_mask].clip(-y_clip, y_clip)
    y_dir_full = (y_all.loc[valid_mask] > 0.0).astype(int)

    n = len(X_train_full)
    if n < 100:
        return None

    cfg = HORIZON_MODEL_CFG.get(h_key, HORIZON_MODEL_CFG["mid"])
    gbm_w = cfg["gbm_w"]
    lin_w = 1.0 - gbm_w
    cv_n_est = max(25, cfg["n_est"] - 10)

    X_latest = feat_df.iloc[[-1]][selected_cols]

    oos_reg_preds, oos_reg_trues = [], []
    oos_cls_probs, oos_cls_trues = [], []

    n_splits = 2 if n >= 220 else 1
    split_points = np.linspace(int(n * 0.55), n - max(25, h_days + 5), n_splits + 1, dtype=int)

    for s_idx in range(n_splits):
        tr_end = split_points[s_idx] - h_days
        te_start = split_points[s_idx]
        te_end = split_points[s_idx + 1]
        if tr_end < 70 or te_end <= te_start:
            continue

        imp = SimpleImputer(strategy="median", keep_empty_features=True)
        X_tr = imp.fit_transform(X_train_full.iloc[:tr_end])
        X_te = imp.transform(X_train_full.iloc[te_start:te_end])

        y_tr_reg = y_reg_full.iloc[:tr_end].values
        y_te_reg = y_reg_full.iloc[te_start:te_end].values
        y_tr_cls = y_dir_full.iloc[:tr_end].values
        y_te_cls = y_dir_full.iloc[te_start:te_end].values

        ridge = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=cfg["ridge_alpha"]))])
        ridge.fit(X_tr, y_tr_reg)
        gbm_reg = make_lgbm_reg(cfg, cv_n_est).fit(X_tr, y_tr_reg)
        pred_reg = gbm_w * gbm_reg.predict(X_te) + lin_w * ridge.predict(X_te)
        oos_reg_preds.extend(pred_reg.tolist())
        oos_reg_trues.extend(y_te_reg.tolist())

        if len(np.unique(y_tr_cls)) < 2:
            prob_cls = np.full(len(X_te), 0.70 if y_tr_cls[0] == 1 else 0.30)
        else:
            w_tr = compute_dir_weights(y_tr_reg, h_days)
            logreg = Pipeline([
                ("sc", StandardScaler()),
                ("m", LogisticRegression(C=cfg["clf_C"], max_iter=300, random_state=42)),
            ])
            logreg.fit(X_tr, y_tr_cls, m__sample_weight=w_tr)
            gbm_clf = make_lgbm_clf(cfg, cv_n_est).fit(X_tr, y_tr_cls, sample_weight=w_tr)
            prob_cls = gbm_w * gbm_clf.predict_proba(X_te)[:, 1] + lin_w * logreg.predict_proba(X_te)[:, 1]

        oos_cls_probs.extend(prob_cls.tolist())
        oos_cls_trues.extend(y_te_cls.tolist())

    oos_reg_preds = np.array(oos_reg_preds) if oos_reg_preds else np.array([0.0])
    oos_reg_trues = np.array(oos_reg_trues) if oos_reg_trues else np.array([0.0])
    residuals = oos_reg_trues - oos_reg_preds
    mae_pct = float(np.mean(np.abs(residuals)) * 100.0) if len(oos_reg_trues) > 5 else 5.0

    oos_cls_probs = np.array(oos_cls_probs) if oos_cls_probs else np.array([0.5])
    oos_cls_trues = np.array(oos_cls_trues) if oos_cls_trues else np.array([1])
    total_cnt = len(oos_cls_trues)

    hit_rate = float(np.mean((oos_cls_probs >= 0.5) == (oos_cls_trues == 1)) * 100.0) if total_cnt > 5 else 52.0

    conf_mask = (oos_cls_probs >= CONF_HI) | (oos_cls_probs <= CONF_LO)
    conf_cnt = int(np.sum(conf_mask))
    conf_hits = int(np.sum((oos_cls_probs[conf_mask] >= 0.5) == (oos_cls_trues[conf_mask] == 1))) if conf_cnt > 0 else 0
    conf_hit_rate = round((conf_hits / conf_cnt) * 100.0, 1) if conf_cnt >= 5 else None

    imp_final = SimpleImputer(strategy="median", keep_empty_features=True)
    X_all_imp = imp_final.fit_transform(X_train_full)
    X_lat_imp = imp_final.transform(X_latest)

    scaler = StandardScaler()
    X_all_sc = scaler.fit_transform(X_all_imp)
    X_lat_sc = scaler.transform(X_lat_imp)

    ridge_final = Ridge(alpha=cfg["ridge_alpha"]).fit(X_all_sc, y_reg_full.values)
    gbm_reg_final = make_lgbm_reg(cfg).fit(X_all_imp, y_reg_full.values)
    pred_ret = float(gbm_w * gbm_reg_final.predict(X_lat_imp)[0] + lin_w * ridge_final.predict(X_lat_sc)[0])

    if len(np.unique(y_dir_full.values)) < 2:
        raw_prob = 0.70 if y_dir_full.values[0] == 1 else 0.30
    else:
        w_full = compute_dir_weights(y_reg_full.values, h_days)
        logreg_final = LogisticRegression(C=cfg["clf_C"], max_iter=300, random_state=42).fit(
            X_all_sc, y_dir_full.values, sample_weight=w_full
        )
        gbm_clf_final = make_lgbm_clf(cfg).fit(X_all_imp, y_dir_full.values, sample_weight=w_full)
        raw_prob = float(
            gbm_w * gbm_clf_final.predict_proba(X_lat_imp)[0, 1]
            + lin_w * logreg_final.predict_proba(X_lat_sc)[0, 1]
        )

    up_prob = max(15.0, min(85.0, raw_prob * 100.0))

    cur_vol = float(feat_df["vol_20d"].iloc[-1]) if pd.notna(feat_df["vol_20d"].iloc[-1]) else 0.02
    med_vol = float(feat_df["vol_20d"].median()) if pd.notna(feat_df["vol_20d"].median()) else 0.02
    vol_ratio = max(0.7, min(1.8, cur_vol / max(med_vol, 0.005)))

    if len(residuals) >= 15:
        q_low = float(np.percentile(residuals, 15)) * vol_ratio
        q_high = float(np.percentile(residuals, 85)) * vol_ratio
    else:
        spread = cur_vol * math.sqrt(h_days) * 1.15
        q_low, q_high = -spread, spread

    min_gap = 0.003 if h_days == 1 else 0.005
    bear_ret = min(pred_ret - min_gap, pred_ret + q_low)
    bull_ret = max(pred_ret + min_gap, pred_ret + q_high)

    upside_pct = max(0.0, bull_ret * 100.0)
    downside_pct = max(0.3 if h_days == 1 else 0.5, -bear_ret * 100.0)
    rr_ratio = round(min(9.9, upside_pct / downside_pct), 2)

    contrib = ridge_final.coef_ * X_lat_sc[0]
    col_map = dict(zip(selected_cols, contrib))
    drivers = []
    for gname, cols in DRIVER_GROUPS.items():
        active_cols = [c for c in cols if c in col_map]
        if not active_cols:
            continue
        val = sum(col_map[c] for c in active_cols) * 100.0
        drivers.append({"name": gname, "impact_pct": round(float(val), 2)})
    drivers.sort(key=lambda d: abs(d["impact_pct"]), reverse=True)

    return {
        "base_ret_pct": round(pred_ret * 100.0, 2),
        "bear_ret_pct": round(bear_ret * 100.0, 2),
        "bull_ret_pct": round(bull_ret * 100.0, 2),
        "rr_ratio": rr_ratio,
        "up_prob": round(up_prob, 1),
        "cv_hit_rate": round(hit_rate, 1),
        "cv_conf_hit_rate": conf_hit_rate,
        "cv_conf_count": conf_cnt,
        "_cv_conf_hits": conf_hits,
        "_cv_total_count": total_cnt,
        "cv_mae_pct": round(mae_pct, 2),
        "drivers": drivers,
    }


def apply_hybrid_overlay(pred: dict, h_key: str, macro_score: int, news_score: float, news_headline: str) -> dict:
    meta = HORIZONS[h_key]
    up_prob = pred["up_prob"]
    macro_shift = ((macro_score - 50.0) / 50.0) * 5.0 * meta["macro_weight"]
    news_shift = max(-8.0, min(8.0, (-news_score / 25.0) * 6.0 * meta["news_weight"]))
    final_prob = round(max(15.0, min(85.0, up_prob + macro_shift + news_shift)), 1)
    is_high_conf = bool(final_prob >= CONF_HI * 100.0 or final_prob <= CONF_LO * 100.0)

    divergence = None
    if up_prob >= 55 and news_score >= 15:
        divergence = "충돌 경고: 차트 강세 vs 단기 악재"
    elif up_prob <= 45 and news_score <= -15:
        divergence = "반전 주목: 차트 약세 vs 호재 유입"

    if final_prob >= 58:
        signal = "강세 확신"
    elif final_prob >= 52:
        signal = "완만한 상승"
    elif final_prob <= 42:
        signal = "하락 경계"
    elif final_prob <= 48:
        signal = "약세 주의"
    else:
        signal = "중립 관망"

    return {
        **pred,
        "final_up_prob": final_prob,
        "is_high_conf": is_high_conf,
        "signal": signal,
        "divergence": divergence,
        "news_score": round(news_score, 1),
        "news_headline": news_headline,
    }


def update_accuracy_ledger(stocks_out: list[dict], price_map: dict[str, pd.DataFrame]) -> dict:
    if os.path.exists(LEDGER_JSON):
        try:
            with open(LEDGER_JSON, "r", encoding="utf-8") as f:
                ledger = json.load(f)
        except Exception:
            ledger = {"records": []}
    else:
        ledger = {"records": []}

    records = ledger.get("records", [])
    meta_map = {u["symbol"]: u for u in UNIVERSE}

    for rec in records:
        u = meta_map.get(rec["symbol"])
        if u:
            rec.setdefault("name", u["name"])
            rec.setdefault("market", u["market"])
            rec.setdefault("group", u["group"])

        if rec.get("graded"):
            continue
        df = price_map.get(rec["symbol"])
        if df is None or df.empty:
            continue
        if rec["horizon"] not in HORIZONS:
            continue

        rec_dt = pd.to_datetime(rec["date"])
        after = df.loc[df.index > rec_dt]
        h_days = HORIZONS[rec["horizon"]]["days"]
        if len(after) >= h_days:
            actual_price = float(after["Close"].iloc[h_days - 1])
            actual_ret = (actual_price / rec["start_price"] - 1.0) * 100.0
            digits = 2 if rec.get("market") == "US" else 0
            pred_up = (
                rec["pred_up_prob"] >= 50.0
                if rec.get("pred_up_prob") is not None
                else rec["pred_ret_pct"] >= 0.0
            )
            rec["actual_price"] = round(actual_price, digits)
            rec["actual_date"] = after.index[h_days - 1].strftime("%Y-%m-%d")
            rec["actual_ret_pct"] = round(actual_ret, 2)
            rec["hit"] = bool(pred_up == (actual_ret > 0.0))
            rec["abs_err"] = round(abs(actual_ret - rec["pred_ret_pct"]), 2)
            rec["graded"] = True

    rec_index = {(r["date"], r["symbol"], r["horizon"]): r for r in records}
    for s in stocks_out:
        base_date = s["last_date"]
        for h_key, h_data in s["horizons"].items():
            key = (base_date, s["symbol"], h_key)
            existing = rec_index.get(key)
            if existing is None:
                new_rec = {
                    "date": base_date,
                    "symbol": s["symbol"],
                    "name": s["name"],
                    "market": s["market"],
                    "group": s["group"],
                    "horizon": h_key,
                    "start_price": s["price"],
                    "pred_ret_pct": h_data["base_ret_pct"],
                    "pred_up_prob": h_data["final_up_prob"],
                    "rr_ratio": h_data["rr_ratio"],
                    "high_conf": bool(h_data["is_high_conf"]),
                    "graded": False,
                }
                records.append(new_rec)
                rec_index[key] = new_rec
            elif not existing.get("graded"):
                # 최초 박제 예측값 고정(Lock) — 메타 정보 누락분만 보완
                existing.setdefault("name", s["name"])
                existing.setdefault("market", s["market"])
                existing.setdefault("group", s["group"])

    # 미채점 건(장기 60D 포함) 절대 보존 + 채점 완료 건 최대 50,000건 유지
    ungraded_recs = [r for r in records if not r.get("graded")]
    graded_recs = [r for r in records if r.get("graded")][-50000:]
    records = graded_recs + ungraded_recs

    with open(LEDGER_JSON, "w", encoding="utf-8") as f:
        json.dump(sanitize({"records": records}), f, ensure_ascii=False)

    summary = {}
    for h_key in HORIZONS:
        graded = [r for r in records if r["horizon"] == h_key and r.get("graded")]
        conf_graded = [r for r in graded if r.get("high_conf")]
        summary[h_key] = {
            "graded_count": len(graded),
            "live_hit_rate": round(sum(1 for r in graded if r["hit"]) / len(graded) * 100.0, 1) if graded else None,
            "live_mae_pct": round(sum(r["abs_err"] for r in graded) / len(graded), 2) if graded else None,
            "conf_graded_count": len(conf_graded),
            "live_conf_hit_rate": (
                round(sum(1 for r in conf_graded if r["hit"]) / len(conf_graded) * 100.0, 1)
                if conf_graded else None
            ),
        }
    return summary


def main():
    t0 = time.time()
    if not os.path.exists(MACRO_CSV_PATH) or not os.path.exists(NEWS_MACRO_JSON):
        run_macro_news()

    macro_df = pd.read_csv(MACRO_CSV_PATH, index_col=0, parse_dates=True)
    macro_feat_df = build_macro_features(macro_df)

    with open(NEWS_MACRO_JSON, "r", encoding="utf-8") as f:
        nm = json.load(f)

    macro_score = nm["macro"]["regime_score"]
    ticker_news = nm["news"].get("ticker_news", {})
    group_news = nm["news"].get("group_news", {})

    symbols = [u["symbol"] for u in UNIVERSE]
    print(f"[INFO] 총 {len(symbols)}개 종목 주가 수집 시작...", flush=True)
    price_map = download_universe_prices(symbols)
    print(f"[INFO] 주가 수집 완료: {len(price_map)}/{len(symbols)}개 ({time.time() - t0:.1f}초)", flush=True)

    stocks_out = []
    t_ml = time.time()
    for idx, item in enumerate(UNIVERSE, start=1):
        sym = item["symbol"]
        df = price_map.get(sym)
        if df is None:
            continue

        feat_df = build_features(df, macro_feat_df, item["market"])
        close = df["Close"]
        cur_price = float(close.iloc[-1])
        chg_1d = float((close.iloc[-1] / close.iloc[-2] - 1.0) * 100.0) if len(close) > 1 else 0.0

        t_news = ticker_news.get(sym, {})
        eff_news_score = float(t_news.get("score", 0.0)) + float(group_news.get(item["group"], 0.0)) * 0.15
        headline = t_news.get("top_headline", "")

        digits = 2 if item["market"] == "US" else 0
        h_results = {}
        for h_key, h_meta in HORIZONS.items():
            raw_pred = fit_and_predict_horizon(feat_df, close, h_key, h_meta["days"], item["market"])
            if not raw_pred:
                continue
            hybrid = apply_hybrid_overlay(raw_pred, h_key, macro_score, eff_news_score, headline)
            hybrid["target_base"] = round(cur_price * (1.0 + hybrid["base_ret_pct"] / 100.0), digits)
            hybrid["target_bear"] = round(cur_price * (1.0 + hybrid["bear_ret_pct"] / 100.0), digits)
            hybrid["target_bull"] = round(cur_price * (1.0 + hybrid["bull_ret_pct"] / 100.0), digits)
            h_results[h_key] = hybrid

        if not h_results:
            continue

        hist_close = close.tail(60)
        stocks_out.append({
            "symbol": sym,
            "name": item["name"],
            "market": item["market"],
            "group": item["group"],
            "price": round(cur_price, digits),
            "chg_1d": round(chg_1d, 2),
            "last_date": close.index[-1].strftime("%Y-%m-%d"),
            "technicals": extract_technicals(df, feat_df, cur_price, digits),
            "history": {
                "dates": [d.strftime("%y-%m-%d") for d in hist_close.index],
                "closes": [round(float(v), digits) for v in hist_close.values],
            },
            "horizons": h_results,
        })

        if idx % 15 == 0 or idx == len(UNIVERSE):
            print(f"[ML 학습] {idx}/{len(UNIVERSE)} 종목 처리 중... ({time.time() - t_ml:.1f}초)", flush=True)

    cv_summary = {}
    cv_conf_summary = {}
    cv_conf_cov = {}
    for h_key in HORIZONS:
        h_items = [s["horizons"][h_key] for s in stocks_out if h_key in s["horizons"]]
        cv_summary[h_key] = round(float(np.mean([x["cv_hit_rate"] for x in h_items])), 1) if h_items else 0.0
        sum_conf_hits = sum(x.get("_cv_conf_hits", 0) for x in h_items)
        sum_conf_cnt = sum(x.get("cv_conf_count", 0) for x in h_items)
        sum_total_cnt = sum(x.get("_cv_total_count", 0) for x in h_items)
        cv_conf_summary[h_key] = round((sum_conf_hits / sum_conf_cnt) * 100.0, 1) if sum_conf_cnt > 0 else None
        cv_conf_cov[h_key] = round((sum_conf_cnt / sum_total_cnt) * 100.0, 1) if sum_total_cnt > 0 else 0.0
        for x in h_items:
            x.pop("_cv_conf_hits", None)
            x.pop("_cv_total_count", None)

    live_summary = update_accuracy_ledger(stocks_out, price_map)

    dashboard = sanitize({
        "updated_at_kst": datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"),
        "stock_count": len(stocks_out),
        "cv_avg_hit_rate": cv_summary,
        "cv_conf_hit_rate": cv_conf_summary,
        "cv_conf_coverage": cv_conf_cov,
        "live_ledger": live_summary,
        "stocks": stocks_out,
    })

    with open(DASHBOARD_JSON, "w", encoding="utf-8") as f:
        json.dump(dashboard, f, ensure_ascii=False, indent=2)
    print(f"[OK] {len(stocks_out)}종목 완료 -> 총 소요 {time.time() - t0:.1f}초", flush=True)


if __name__ == "__main__":
    main()
