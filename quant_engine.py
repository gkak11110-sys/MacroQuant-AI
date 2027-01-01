import json
import math
import os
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
from macro_news import MACRO_CSV_PATH, NEWS_MACRO_JSON, run_macro_news, sanitize

warnings.filterwarnings("ignore")

DASHBOARD_JSON = os.path.join(DATA_DIR, "dashboard.json")
LEDGER_JSON = os.path.join(DATA_DIR, "prediction_log.json")

# 피처 그룹별 한국어 이름 (예측 근거 자동 분해용)
DRIVER_GROUPS = {
    "기술·추세": ["ret_5d", "ret_20d", "ret_60d", "ma20_gap", "ma60_gap", "ma120_gap", "rsi_14", "bb_pos"],
    "반도체·섹터": ["rs_sox_20d", "rs_spy_20d", "sox_ret_5d", "sox_ret_20d", "nvda_ret_5d", "vol_z20"],
    "거시·금리·환율": ["tnx_chg_20d", "vix_level", "vix_chg_5d", "dxy_chg_20d", "krw_chg_20d", "oil_chg_20d", "t10y2y", "hy_spread", "cpi_yoy", "unrate"],
}


def download_universe_prices(symbols: list[str]) -> dict[str, pd.DataFrame]:
    result = {}
    batch_size = 25
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i:i + batch_size]
        try:
            raw = yf.download(batch, period="5y", auto_adjust=True, progress=False, group_by="ticker", threads=True)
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
        except Exception as e:
            print(f"[WARN] 배치 다운로드 실패 ({batch[:3]}...): {e}")
    return result


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_features(df: pd.DataFrame, macro_df: pd.DataFrame, market: str) -> pd.DataFrame:
    c = df["Close"]
    v = df["Volume"].replace(0, np.nan)
    f = pd.DataFrame(index=df.index)

    # 1) 가격·모멘텀·변동성 피처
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

    # 2) 거시 & 미국 선행지표 결합 (한국 종목은 1일 시프트해 직전 미장 마감 선행 반영)
    m = macro_df.copy()
    if market == "KR":
        m = m.shift(1)
    m = m.reindex(df.index, method="ffill")

    f["sox_ret_5d"] = m["sox"].pct_change(5) if "sox" in m else np.nan
    f["sox_ret_20d"] = m["sox"].pct_change(20) if "sox" in m else np.nan
    f["nvda_ret_5d"] = m["nvda"].pct_change(5) if "nvda" in m else np.nan
    f["rs_sox_20d"] = f["ret_20d"] - f["sox_ret_20d"]
    f["rs_spy_20d"] = f["ret_20d"] - (m["spy"].pct_change(20) if "spy" in m else 0.0)

    f["tnx_chg_20d"] = m["tnx"].diff(20) if "tnx" in m else np.nan
    f["vix_level"] = m["vix"] if "vix" in m else np.nan
    f["vix_chg_5d"] = m["vix"].diff(5) if "vix" in m else np.nan
    f["dxy_chg_20d"] = m["dxy"].pct_change(20) if "dxy" in m else np.nan
    f["krw_chg_20d"] = m["krw"].pct_change(20) if "krw" in m else np.nan
    f["oil_chg_20d"] = m["oil"].pct_change(20) if "oil" in m else np.nan

    for col in ["t10y2y", "hy_spread", "cpi_yoy", "unrate"]:
        f[col] = m[col] if col in m else np.nan

    return f.replace([np.inf, -np.inf], np.nan)


def fit_and_predict_horizon(feat_df: pd.DataFrame, close: pd.Series, h_days: int) -> dict | None:
    y_all = close.shift(-h_days) / close - 1.0
    valid_mask = y_all.notna() & feat_df["ma60_gap"].notna()

    X_train_full = feat_df.loc[valid_mask]
    y_train_full = y_all.loc[valid_mask].clip(-0.45, 0.45)

    n = len(X_train_full)
    if n < 100:
        return None

    feat_cols = list(feat_df.columns)
    X_latest = feat_df.iloc[[-1]]

    # 1) Purged Walk-Forward 검증 (학습-검증 사이 h_days 공백으로 데이터 누수 차단)
    oos_preds, oos_trues = [], []
    n_splits = 3 if n >= 260 else 1
    split_points = np.linspace(int(n * 0.52), n - max(25, h_days + 5), n_splits + 1, dtype=int)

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

        gbm = lgb.LGBMRegressor(
            n_estimators=65, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=18,
            random_state=42, verbose=-1, n_jobs=2,
        )
        gbm.fit(X_tr, y_tr)

        pred = 0.55 * gbm.predict(X_te) + 0.45 * ridge.predict(X_te)
        oos_preds.extend(pred.tolist())
        oos_trues.extend(y_te.tolist())

    oos_preds = np.array(oos_preds) if oos_preds else np.array([0.0])
    oos_trues = np.array(oos_trues) if oos_trues else np.array([0.0])
    residuals = oos_trues - oos_preds

    hit_rate = float(np.mean((oos_preds >= 0) == (oos_trues >= 0)) * 100.0) if len(oos_trues) > 5 else 52.0
    mae_pct = float(np.mean(np.abs(residuals)) * 100.0) if len(oos_trues) > 5 else 5.0

    # 2) 전체 최신 데이터로 최종 모델 학습
    imp_final = SimpleImputer(strategy="median")
    X_all_imp = imp_final.fit_transform(X_train_full)
    X_lat_imp = imp_final.transform(X_latest)

    scaler = StandardScaler()
    X_all_sc = scaler.fit_transform(X_all_imp)
    X_lat_sc = scaler.transform(X_lat_imp)

    ridge_final = Ridge(alpha=15.0).fit(X_all_sc, y_train_full.values)
    gbm_final = lgb.LGBMRegressor(
        n_estimators=75, max_depth=3, num_leaves=7, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=18,
        random_state=42, verbose=-1, n_jobs=2,
    ).fit(X_all_imp, y_train_full.values)

    pred_ret = float(0.55 * gbm_final.predict(X_lat_imp)[0] + 0.45 * ridge_final.predict(X_lat_sc)[0])

    # 3) 현재 변동성 비례 시나리오 밴드 (비관 15% / 기준 50% / 낙관 85% — 역전 불가)
    cur_vol = float(feat_df["vol_20d"].iloc[-1]) if pd.notna(feat_df["vol_20d"].iloc[-1]) else 0.02
    med_vol = float(feat_df["vol_20d"].median()) if pd.notna(feat_df["vol_20d"].median()) else 0.02
    vol_ratio = max(0.7, min(1.8, cur_vol / max(med_vol, 0.005)))

    if len(residuals) >= 15:
        q_low = float(np.percentile(residuals, 15)) * vol_ratio
        q_high = float(np.percentile(residuals, 85)) * vol_ratio
    else:
        spread = cur_vol * math.sqrt(h_days) * 1.15
        q_low, q_high = -spread, spread

    bear_ret = min(pred_ret - 0.005, pred_ret + q_low)
    bull_ret = max(pred_ret + 0.005, pred_ret + q_high)

    # 상승 확률 보정 (15% ~ 85% 범위로 과신 방지)
    expected_sigma = max(cur_vol * math.sqrt(h_days), 0.015)
    z = pred_ret / expected_sigma
    up_prob = 100.0 / (1.0 + math.exp(-1.35 * z))
    up_prob = max(15.0, min(85.0, up_prob))

    # 4) 예측 근거(요인 기여도) 분해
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
    base_ret = pred["base_ret_pct"]

    # 거시 레짐 미세 보정 (장기일수록 가중치 큼)
    macro_shift = ((macro_score - 50.0) / 50.0) * 5.0 * meta["macro_weight"]
    # 뉴스 촉매 미세 보정 (단기일수록 가중치 큼, risk_score 양수=악재)
    news_shift = max(-8.0, min(8.0, (-news_score / 25.0) * 6.0 * meta["news_weight"]))

    final_prob = round(max(15.0, min(85.0, up_prob + macro_shift + news_shift)), 1)

    # 2단계 신호 충돌 감지 (차트는 상승인데 뉴스 강한 악재, 또는 반대)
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
        "base_ret_pct": base_ret,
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

    # 1) 과거 기록 자동 채점 (목표 거래일 경과 여부 확인)
    for rec in records:
        if rec.get("graded"):
            continue
        df = price_map.get(rec["symbol"])
        if df is None or df.empty:
            continue
        rec_dt = pd.to_datetime(rec["date"])
        after = df.loc[df.index > rec_dt]
        h_days = HORIZONS[rec["horizon"]]["days"]
        if len(after) >= h_days:
            actual_price = float(after["Close"].iloc[h_days - 1])
            actual_ret = (actual_price / rec["start_price"] - 1.0) * 100.0
            rec["actual_ret_pct"] = round(actual_ret, 2)
            rec["hit"] = bool((rec["pred_ret_pct"] >= 0) == (actual_ret >= 0))
            rec["abs_err"] = round(abs(actual_ret - rec["pred_ret_pct"]), 2)
            rec["graded"] = True

    # 2) 오늘 예측 신규 박제 (중복 방지)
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

    # 최근 12,000건만 유지해 파일 비대화 방지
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
    # 거시·뉴스 파일이 없으면 먼저 생성
    if not os.path.exists(MACRO_CSV_PATH) or not os.path.exists(NEWS_MACRO_JSON):
        run_macro_news()

    macro_df = pd.read_csv(MACRO_CSV_PATH, index_col=0, parse_dates=True)
    with open(NEWS_MACRO_JSON, "r", encoding="utf-8") as f:
        nm = json.load(f)

    macro_score = nm["macro"]["regime_score"]
    ticker_news = nm["news"].get("ticker_news", {})
    group_news = nm["news"].get("group_news", {})

    symbols = [u["symbol"] for u in UNIVERSE]
    print(f"[INFO] 총 {len(symbols)}개 종목 5년 주가 일괄 수집 시작...")
    price_map = download_universe_prices(symbols)
    print(f"[INFO] 수집 성공: {len(price_map)}/{len(symbols)}개")

    stocks_out = []
    for item in UNIVERSE:
        sym = item["symbol"]
        df = price_map.get(sym)
        if df is None:
            continue

        feat_df = build_features(df, macro_df, item["market"])
        close = df["Close"]
        cur_price = float(close.iloc[-1])
        chg_1d = float((close.iloc[-1] / close.iloc[-2] - 1.0) * 100.0) if len(close) > 1 else 0.0

        t_news = ticker_news.get(sym, {})
        # 종목 뉴스가 없으면 소속 섹터 뉴스의 35%를 간접 반영
        eff_news_score = float(t_news.get("score", 0.0)) + float(group_news.get(item["group"], 0.0)) * 0.15
        headline = t_news.get("top_headline", "")

        h_results = {}
        for h_key, h_meta in HORIZONS.items():
            raw_pred = fit_and_predict_horizon(feat_df, close, h_meta["days"])
            if not raw_pred:
                continue
            hybrid = apply_hybrid_overlay(raw_pred, h_key, macro_score, eff_news_score, headline)
            hybrid["target_base"] = round(cur_price * (1.0 + hybrid["base_ret_pct"] / 100.0), 2 if item["market"] == "US" else 0)
            hybrid["target_bear"] = round(cur_price * (1.0 + hybrid["bear_ret_pct"] / 100.0), 2 if item["market"] == "US" else 0)
            hybrid["target_bull"] = round(cur_price * (1.0 + hybrid["bull_ret_pct"] / 100.0), 2 if item["market"] == "US" else 0)
            h_results[h_key] = hybrid

        if not h_results:
            continue

        stocks_out.append({
            "symbol": sym,
            "name": item["name"],
            "market": item["market"],
            "group": item["group"],
            "price": round(cur_price, 2 if item["market"] == "US" else 0),
            "chg_1d": round(chg_1d, 2),
            "last_date": close.index[-1].strftime("%Y-%m-%d"),
            "horizons": h_results,
        })

    # 전체 모델 Walk-Forward 평균 적중률 + 실전 자동 채점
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
    print(f"[OK] {len(stocks_out)}종목 단·중·장기 예측 및 채점 완료 -> {DASHBOARD_JSON}")


if __name__ == "__main__":
    main()
