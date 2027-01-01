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
        n_estimators=n_estimators,
        max_depth=3,
        num_leaves=7,
        learning_rate=0.06,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=18,
        force_row_wise=True,
        n_jobs=1,
        random_state=42,
        verbose=-1,
    )


def fit_and_predict_horizon(feat_df: pd.DataFrame, close: pd.Series, h_days: int) -> dict | None:
    y_all = close.shift(-h_days) / close - 1.0
    valid_mask = y_all.notna() & feat_df["ma60_gap"].notna()

    y_clip = 0.15 if h_days == 1 else 0.45
    X_train_full = feat_df.loc[valid_mask]
    y_train_full = y_all.loc[valid_mask].clip(-y_clip, y_clip)

    n = len(X_train_full)
    if n < 100:
        return None

    feat_cols = list(feat_df.columns)
    X_latest = feat_df.iloc[[-1]]

    # Purged Walk-Forward 검증 (학습-검증 사이 h_days 공백으로 데이터 누수 차단)
    oos_preds, oos_trues = [], []
    n_splits = 2 if n >= 220 else 1
    split_points = np.linspace(int(n * 0.55), n - max(25, h_days + 5), n_splits + 1, dtype=int)

    for s_idx in range(n_splits):
        tr_end = split_points[s_idx] - h_days
        te_start = split_points[s_idx]
        te_end = split_points[s_idx + 1]
        if tr_end < 70 or te_end <= te_start:
            continue

        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(X_train_full.iloc[:tr_end])
        y_tr = y_train_full.iloc[:tr_end].values
        X_te = imp.transform(X_train_full.iloc[te_start:te_end])
        y_te = y_train_full.iloc[te_start:te_end].values

        ridge = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=15.0))])
        ridge.fit(X_tr, y_tr)
        gbm = make_lgbm(45).fit(X_tr, y_tr)

        pred = 0.55 * gbm.predict(X_te) + 0.45 * ridge.predict(X_te)
        oos_preds.extend(pred.tolist())
        oos_trues.extend(y_te.tolist())

    oos_preds = np.array(oos_preds) if oos_preds else np.array([0.0])
    oos_trues = np.array(oos_trues) if oos_trues else np.array([0.0])
    residuals = oos_trues - oos_preds

    hit_rate = float(np.mean((oos_preds >= 0) == (oos_trues >= 0)) * 100.0) if len(oos_trues) > 5 else 52.0
    mae_pct = float(np.mean(np.abs(residuals)) * 100.0) if len(oos_trues) > 5 else 5.0

    imp_final = SimpleImputer(strategy="median")
    X_all_imp = imp_final.fit_transform(X_train_full)
    X_lat_imp = imp_final.transform(X_latest)

    scaler = StandardScaler()
    X_all_sc = scaler.fit_transform(X_all_imp)
    X_lat_sc = scaler.transform(X_lat_imp)

    ridge_final = Ridge(alpha=15.0).fit(X_all_sc, y_train_full.values)
    gbm_final = make_lgbm(55).fit(X_all_imp, y_train_full.values)

    pred_ret = float(0.55 * gbm_final.predict(X_lat_imp)[0] + 0.45 * ridge_final.predict(X_lat_sc)[0])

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

    expected_sigma = max(cur_vol * math.sqrt(h_days), 0.008 * math.sqrt(h_days))
    z = pred_ret / expected_sigma
    up_prob = max(15.0, min(85.0, 100.0 / (1.0 + math.exp(-1.35 * z))))

    contrib = ridge_final.coef_ * X_lat_sc[0]
    col_map = dict(zip(feat_cols, contrib))
    drivers = []
    for gname, cols in DRIVER_GROUPS.items():
        val = sum(col_map.get(c, 0.0) for c in cols) * 100.0
        drivers.append({"name": gname, "impact_pct": round(float(val), 2)})
    drivers.sort(key=lambda d: abs(d["impact_pct"]), reverse=True)

    return {
        "base_ret_pct": round(pred_ret * 100.0, 2),
        "bear_ret_pct": round(bear_ret * 100.0, 2),
        "bull_ret_pct": round(bull_ret * 100.0, 2),
        "up_prob": round(up_prob, 1),
        "cv_hit_rate": round(hit_rate, 1),
        "cv_mae_pct": round(mae_pct, 2),
        "drivers": drivers,
    }


def apply_hybrid_overlay(pred: dict, h_key: str, macro_score: int, news_score: float, news_headline: str) -> dict:
    meta = HORIZONS[h_key]
    up_prob = pred["up_prob"]
    macro_shift = ((macro_score - 50.0) / 50.0) * 5.0 * meta["macro_weight"]
    news_shift = max(-8.0, min(8.0, (-news_score / 25.0) * 6.0 * meta["news_weight"]))
    final_prob = round(max(15.0, min(85.0, up_prob + macro_shift + news_shift)), 1)

    divergence = None
    if up_prob >= 55 and news_score >= 18:
        divergence = "충돌 경고: 차트 강세 vs 단기 악재"
    elif up_prob <= 45 and news_score <= -18:
        divergence = "반전 주목: 차트 약세 vs 호재 유입"

    if final_prob >= 60:
        signal = "강세 우위"
    elif final_prob >= 52:
        signal = "완만한 상승"
    elif final_prob <= 40:
        signal = "하락 경계"
    elif final_prob <= 48:
        signal = "약세 주의"
    else:
        signal = "중립 관망"

    return {
        **pred,
        "final_up_prob": final_prob,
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
    today_str = datetime.now(KST).strftime("%Y-%m-%d")

    for rec in records:
        if rec.get("graded"):
            continue
        df = price_map.get(rec["symbol"])
        if df is None or df.empty:
            continue
        rec_dt = pd.to_datetime(rec["date"])
        after = df.loc[df.index > rec_dt]
        if rec["horizon"] not in HORIZONS:
            continue
        h_days = HORIZONS[rec["horizon"]]["days"]
        if len(after) >= h_days:
            actual_price = float(after["Close"].iloc[h_days - 1])
            actual_ret = (actual_price / rec["start_price"] - 1.0) * 100.0
            rec["actual_ret_pct"] = round(actual_ret, 2)
            rec["hit"] = bool((rec["pred_ret_pct"] >= 0) == (actual_ret >= 0))
            rec["abs_err"] = round(abs(actual_ret - rec["pred_ret_pct"]), 2)
            rec["graded"] = True

    existing_keys = {(r["date"], r["symbol"], r["horizon"]) for r in records}
    for s in stocks_out:
        for h_key, h_data in s["horizons"].items():
            key = (today_str, s["symbol"], h_key)
            if key not in existing_keys:
                records.append({
                    "date": today_str,
                    "symbol": s["symbol"],
                    "horizon": h_key,
                    "start_price": s["price"],
                    "pred_ret_pct": h_data["base_ret_pct"],
                    "graded": False,
                })

    records = records[-12000:]
    with open(LEDGER_JSON, "w", encoding="utf-8") as f:
        json.dump(sanitize({"records": records}), f, ensure_ascii=False)

    summary = {}
    for h_key in HORIZONS:
        graded = [r for r in records if r["horizon"] == h_key and r.get("graded")]
        summary[h_key] = {
            "graded_count": len(graded),
            "live_hit_rate": round(sum(1 for r in graded if r["hit"]) / len(graded) * 100.0, 1) if graded else None,
            "live_mae_pct": round(sum(r["abs_err"] for r in graded) / len(graded), 2) if graded else None,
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

        h_results = {}
        for h_key, h_meta in HORIZONS.items():
            raw_pred = fit_and_predict_horizon(feat_df, close, h_meta["days"])
            if not raw_pred:
                continue
            hybrid = apply_hybrid_overlay(raw_pred, h_key, macro_score, eff_news_score, headline)
            digits = 2 if item["market"] == "US" else 0
            hybrid["target_base"] = round(cur_price * (1.0 + hybrid["base_ret_pct"] / 100.0), digits)
            hybrid["target_bear"] = round(cur_price * (1.0 + hybrid["bear_ret_pct"] / 100.0), digits)
            hybrid["target_bull"] = round(cur_price * (1.0 + hybrid["bull_ret_pct"] / 100.0), digits)
            h_results[h_key] = hybrid

        if not h_results:
            continue

        digits = 2 if item["market"] == "US" else 0
        hist_close = close.tail(60)
        stocks_out.append({
            "symbol": sym,
            "name": item["name"],
            "market": item["market"],
            "group": item["group"],
            "price": round(cur_price, digits),
            "chg_1d": round(chg_1d, 2),
            "last_date": close.index[-1].strftime("%Y-%m-%d"),
            "history": {
                "dates": [d.strftime("%y-%m-%d") for d in hist_close.index],
                "closes": [round(float(v), digits) for v in hist_close.values],
            },
            "horizons": h_results,
        })
        if idx % 15 == 0 or idx == len(UNIVERSE):
            print(f"[ML 학습] {idx}/{len(UNIVERSE)} 종목 처리 중... ({time.time() - t_ml:.1f}초)", flush=True)

    cv_summary = {}
    for h_key in HORIZONS:
        vals = [s["horizons"][h_key]["cv_hit_rate"] for s in stocks_out if h_key in s["horizons"]]
        cv_summary[h_key] = round(float(np.mean(vals)), 1) if vals else 0.0

    live_summary = update_accuracy_ledger(stocks_out, price_map)

    dashboard = sanitize({
        "updated_at_kst": datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"),
        "stock_count": len(stocks_out),
        "cv_avg_hit_rate": cv_summary,
        "live_ledger": live_summary,
        "stocks": stocks_out,
    })

    with open(DASHBOARD_JSON, "w", encoding="utf-8") as f:
        json.dump(dashboard, f, ensure_ascii=False, indent=2)
    print(f"[OK] {len(stocks_out)}종목 완료 -> 총 소요 {time.time() - t0:.1f}초", flush=True)


if __name__ == "__main__":
    main()
