import json
import math
import os
import re
import signal
import time
from datetime import date, datetime, timedelta, timezone
from io import StringIO
from urllib.parse import quote

import feedparser
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from deep_translator import GoogleTranslator

from config import DATA_DIR, FRED_SERIES, KST, MACRO_TICKERS, UNIVERSE

os.makedirs(DATA_DIR, exist_ok=True)
MACRO_CSV_PATH = os.path.join(DATA_DIR, "macro_history.csv")
NEWS_MACRO_JSON = os.path.join(DATA_DIR, "news_macro.json")
HISTORY_CSV_PATH = os.path.join(DATA_DIR, "macro_news_history.csv")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/rss+xml, application/xml, text/xml, */*;q=0.8",
}

EARNINGS_WATCH = [
    {"symbol": "NVDA", "name": "엔비디아"},
    {"symbol": "TSM", "name": "TSMC"},
    {"symbol": "ASML", "name": "ASML"},
    {"symbol": "AVGO", "name": "브로드컴"},
    {"symbol": "AMD", "name": "AMD"},
    {"symbol": "MU", "name": "마이크론"},
    {"symbol": "MSFT", "name": "마이크로소프트"},
    {"symbol": "AAPL", "name": "애플"},
]

MANUAL_EVENTS = []

RSS_QUERIES = [
    {"query": "(반도체 OR 관세 OR 삼성전자 OR SK하이닉스 OR HBM) when:4d", "lang": "ko", "gl": "KR", "ceid": "KR:ko"},
    {"query": "(연준 OR 금리 OR 미국 증시 OR 환율 OR 전력기기) when:4d", "lang": "ko", "gl": "KR", "ceid": "KR:ko"},
    {"query": "(NVIDIA OR TSMC OR ASML OR semiconductor OR tariff) when:4d", "lang": "en", "gl": "US", "ceid": "US:en"},
    {"query": "(Federal Reserve OR inflation OR recession OR AI data center) when:4d", "lang": "en", "gl": "US", "ceid": "US:en"},
    {"query": "(Microsoft OR Apple OR Broadcom OR Micron OR AMD stock) when:4d", "lang": "en", "gl": "US", "ceid": "US:en"},
]

DIRECT_RSS_FEEDS = [
    {
        "url": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=NVDA,TSM,ASML,AVGO,AMD,MU,MSFT,AAPL&region=US&lang=en-US",
        "lang": "en",
        "source": "Yahoo Finance",
    },
    {
        "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=15839135",
        "lang": "en",
        "source": "CNBC Markets",
    },
    {
        "url": "https://www.hankyung.com/feed/finance",
        "lang": "ko",
        "source": "한국경제",
    },
    {
        "url": "https://www.mk.co.kr/rss/50200011/",
        "lang": "ko",
        "source": "매일경제",
    },
]

# 중립 단어(금리, 환율, fed, inflation) 제거 -> 방향성이 명확한 키워드만 점수 반영
RISK_LEXICON = {
    "macro": {
        "name": "거시·금리",
        "ko": {
            "금리 인상": 20, "매파": 15, "스태그플레이션": 24, "경기 침체": 22, "침체 우려": 18,
            "물가 쇼크": 20, "인플레이션 재점화": 18, "국채금리 급등": 16, "환율 급등": 15,
            "유가 급등": 14, "긴축": 14, "파월 경고": 16, "신용경색": 22,
            "금리 인하": -14, "물가 둔화": -12, "연착륙": -12, "비둘기파": -12, "환율 안정": -8,
        },
        "en": {
            "rate hike": 20, "hawkish": 15, "stagflation": 24, "recession": 22, "inflation surge": 20,
            "hotter than expected": 16, "yield spike": 16, "higher for longer": 16, "tightening": 14,
            "rate cut": -14, "cooling inflation": -12, "soft landing": -12, "dovish": -12,
        },
    },
    "policy": {
        "name": "관세·규제",
        "ko": {
            "관세 부과": 20, "보복 관세": 22, "관세 폭탄": 22, "관세": 10, "수출 규제": 20,
            "수출 통제": 20, "반도체 제재": 22, "대중 제재": 16, "AI 규제": 12, "반독점": 14,
            "보조금 폐지": 18, "지정학": 14, "전쟁": 20, "공급망 차질": 16,
            "관세 면제": -16, "관세 유예": -14, "규제 완화": -14, "제재 완화": -14, "보조금 확정": -12,
        },
        "en": {
            "tariff": 12, "export control": 20, "chip ban": 22, "sanction": 18, "trade war": 20,
            "restriction": 14, "blacklisted": 18, "antitrust": 14, "geopolitical": 14, "ai regulation": 12,
            "tariff exemption": -16, "tariff pause": -14, "ease restriction": -14,
        },
    },
    "semi_ai": {
        "name": "반도체·AI 실적",
        "ko": {
            "어닝 쇼크": 22, "실적 하회": 18, "가이던스 하향": 22, "투자의견 하향": 16,
            "재고 과잉": 16, "감산": 14, "수율 문제": 18, "발주 취소": 22, "납품 지연": 16,
            "AI 거품": 16, "고점 논란": 14, "급락": 16, "폭락": 20, "적자 전환": 18, "하락": 6, "약세": 6,
            "어닝 서프라이즈": -16, "실적 상회": -14, "사상 최대": -12, "대규모 수주": -16,
            "공급 계약": -14, "증설": -10, "목표가 상향": -12, "신고가": -10, "강세": -6, "반등": -6, "상승": -6,
        },
        "en": {
            "earnings miss": 22, "guidance cut": 22, "lowered outlook": 20, "downgrade": 16,
            "oversupply": 16, "yield issue": 18, "order cut": 22, "delay": 14, "ai bubble": 16,
            "sell-off": 15, "selloff": 15, "plunge": 18, "slump": 15, "weak demand": 18, "drop": 6, "falls": 6, "slide": 6,
            "earnings beat": -16, "raises guidance": -18, "upgrade": -12, "record revenue": -14,
            "strong demand": -14, "major order": -14, "rally": -10, "surge": -10, "jumps": -9, "gains": -6, "soars": -10,
        },
    },
}

RELIEF_MODIFIERS = {
    "ko": ["우려 해소", "우려 완화", "피했다", "철회", "면제", "유예", "기각", "벗어나"],
    "en": ["fears ease", "ease concerns", "avoid", "exempt", "pause tariff", "dismiss", "rebound"],
}

GLOSSARY = {
    "매파적인": "매파적(긴축 선호)",
    "비둘기파적인": "비둘기파적(완화 선호)",
    "지침을 낮추": "가이던스(실적 전망) 하향",
    "지침 하향": "가이던스 하향",
    "칩 금지": "반도체 수출 금지",
    "칩 주식": "반도체주",
    "판매 중단": "매도세",
}


class StepTimeoutError(Exception):
    pass


def run_with_timeout(seconds: int, fn, *args, **kwargs):
    if not hasattr(signal, "SIGALRM"):
        return fn(*args, **kwargs)

    def _handler(signum, frame):
        raise StepTimeoutError(f"{seconds}초 타임아웃 초과")

    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        return fn(*args, **kwargs)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def safe_float(val, default: float) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def sanitize(obj):
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(float(obj), 4)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def load_previous_news() -> dict | None:
    if not os.path.exists(NEWS_MACRO_JSON):
        return None
    try:
        with open(NEWS_MACRO_JSON, "r", encoding="utf-8") as f:
            prev = json.load(f)
        news = prev.get("news")
        if isinstance(news, dict) and news.get("analyzed_count", 0) > 0:
            return news
    except Exception:
        pass
    return None


def fetch_fred_series(series_id: str, lag_days: int, yoy: bool) -> pd.Series | None:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        r = requests.get(url, timeout=10, headers=HEADERS)
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
        dt = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        vals = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        s = pd.Series(vals.values, index=dt).dropna().sort_index()
        if yoy:
            s = (s.pct_change(12) * 100.0).dropna()
        s.index = s.index + pd.Timedelta(days=lag_days)
        return s
    except Exception as e:
        print(f"[WARN] FRED {series_id} 스킵: {e}", flush=True)
        return None


def build_macro_dataset() -> tuple[pd.DataFrame, dict]:
    print("[1/4] 글로벌 거시지표 수집 시작...", flush=True)
    tickers = list(MACRO_TICKERS.values())
    raw = run_with_timeout(
        45,
        yf.download,
        tickers,
        period="6y",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        threads=False,
        timeout=15,
    )

    series_map = {}
    for key, sym in MACRO_TICKERS.items():
        try:
            sub = raw[sym] if isinstance(raw.columns, pd.MultiIndex) else raw
            close = sub["Close"].dropna()
            close.index = pd.to_datetime(close.index).tz_localize(None)
            series_map[key] = close
        except Exception as e:
            print(f"[WARN] 거시 티커 {sym} 추출 실패: {e}", flush=True)

    macro_df = pd.DataFrame(series_map).sort_index().ffill()
    if macro_df.empty:
        raise RuntimeError("거시지표 수집 결과가 비어 있습니다.")

    fred_latest = {}
    for key, meta in FRED_SERIES.items():
        s = fetch_fred_series(meta["id"], meta["lag_days"], meta["yoy"])
        if s is not None and not s.empty:
            fred_latest[key] = round(float(s.iloc[-1]), 2)
            macro_df[key] = s.reindex(macro_df.index, method="ffill")
        else:
            macro_df[key] = np.nan

    macro_df.to_csv(MACRO_CSV_PATH)
    print(f"[1/4] 거시지표 저장 완료 ({len(macro_df)}행)", flush=True)

    latest = macro_df.iloc[-1]
    prev20 = macro_df.iloc[-21] if len(macro_df) > 21 else macro_df.iloc[0]

    vix = safe_float(latest.get("vix"), 18.0)
    prev_vix = safe_float(prev20.get("vix"), vix)
    tnx = safe_float(latest.get("tnx"), 4.2)
    tnx_chg = tnx - safe_float(prev20.get("tnx"), tnx)
    krw = safe_float(latest.get("krw"), 1380.0)
    krw_chg = (krw / safe_float(prev20.get("krw"), krw) - 1.0) * 100.0
    sox_now = safe_float(latest.get("sox"), 5000.0)
    sox_chg = (sox_now / safe_float(prev20.get("sox"), sox_now) - 1.0) * 100.0
    spy_now = safe_float(latest.get("spy"), 5500.0)
    spy_chg = (spy_now / safe_float(prev20.get("spy"), spy_now) - 1.0) * 100.0
    t10y2y = safe_float(fred_latest.get("t10y2y"), 0.2)
    cpi_yoy = safe_float(fred_latest.get("cpi_yoy"), 2.8)
    hy = safe_float(fred_latest.get("hy_spread"), 3.5)

    regime_score = 55.0
    if vix >= 28:
        regime_score -= 22
    elif vix >= 21:
        regime_score -= 10
    elif vix <= 15:
        regime_score += 8
    if hy >= 5.0:
        regime_score -= 15
    elif hy <= 3.5:
        regime_score += 5
    if tnx_chg >= 0.35:
        regime_score -= 12
    elif tnx_chg <= -0.25:
        regime_score += 8
    if cpi_yoy >= 3.5:
        regime_score -= 10
    elif cpi_yoy <= 2.6:
        regime_score += 6
    if t10y2y < 0:
        regime_score -= 8
    if krw_chg >= 2.5:
        regime_score -= 8
    elif krw_chg <= -1.5:
        regime_score += 5

    regime_score += max(-15, min(15, sox_chg * 1.1))
    regime_score += max(-10, min(10, spy_chg * 1.2))
    regime_score = int(max(5, min(95, round(regime_score))))

    if regime_score >= 65:
        regime_label, regime_color = "위험선호 (Risk-On)", "#22c55e"
    elif regime_score >= 48:
        regime_label, regime_color = "중립·순환매", "#38bdf8"
    elif regime_score >= 33:
        regime_label, regime_color = "금리·변동성 경계", "#f59e0b"
    else:
        regime_label, regime_color = "침체·위험회피 (Risk-Off)", "#ef4444"

    macro_snapshot = {
        "regime_score": regime_score,
        "regime_label": regime_label,
        "regime_color": regime_color,
        "indicators": {
            "US10Y": {"val": round(tnx, 2), "chg20": round(tnx_chg, 2), "unit": "%", "name": "미 국채 10년"},
            "VIX": {"val": round(vix, 2), "chg20": round(vix - prev_vix, 2), "unit": "", "name": "공포지수 VIX"},
            "USDKRW": {"val": round(krw, 1), "chg20": round(krw_chg, 2), "unit": "원", "name": "원/달러 환율"},
            "SOX": {"val": round(sox_now, 1), "chg20": round(sox_chg, 2), "unit": "pt", "name": "필라델피아 반도체"},
            "T10Y2Y": {"val": round(t10y2y, 2), "chg20": 0.0, "unit": "%p", "name": "장단기 금리차"},
            "CPI": {"val": round(cpi_yoy, 2), "chg20": 0.0, "unit": "%", "name": "미국 CPI(YoY)"},
        },
    }
    return macro_df, macro_snapshot


def clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\n", " ")).strip()


def norm_key(title: str) -> str:
    t = re.sub(r"\s*[-|–]\s*[^-|–]+$", "", title)
    return re.sub(r"[^a-zA-Z0-9가-힣]", "", t.lower())[:45]


def _parse_entry_time(entry, fallback: datetime) -> datetime:
    t_struct = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
    if t_struct:
        try:
            return datetime(*t_struct[:6], tzinfo=timezone.utc)
        except Exception:
            pass
    return fallback


def collect_news() -> list[dict]:
    print("[2/4] 한·영 다중 소스 RSS 뉴스 수집 시작...", flush=True)
    items = []
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=96)

    g_cnt = 0
    for cfg in RSS_QUERIES:
        url = (
            f"https://news.google.com/rss/search?q={quote(cfg['query'])}"
            f"&hl={cfg['lang']}&gl={cfg['gl']}&ceid={cfg['ceid']}"
        )
        try:
            resp = requests.get(url, timeout=8, headers=HEADERS)
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)
            for entry in feed.entries[:40]:
                pub = _parse_entry_time(entry, now)
                if pub < cutoff:
                    continue
                title = clean_text(entry.get("title", ""))
                if not title:
                    continue
                src = entry.source.title if hasattr(entry, "source") and hasattr(entry.source, "title") else "Google News"
                items.append({
                    "title": title,
                    "link": entry.get("link", ""),
                    "source": src,
                    "lang": cfg["lang"],
                    "pub_utc": pub,
                })
                g_cnt += 1
        except Exception as e:
            print(f"[WARN] Google RSS 스킵 ({cfg['lang']}): {e}", flush=True)

    d_cnt = 0
    for cfg in DIRECT_RSS_FEEDS:
        try:
            resp = requests.get(cfg["url"], timeout=8, headers=HEADERS)
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)
            for entry in feed.entries[:30]:
                pub = _parse_entry_time(entry, now)
                if pub < cutoff:
                    continue
                title = clean_text(entry.get("title", ""))
                if not title:
                    continue
                items.append({
                    "title": title,
                    "link": entry.get("link", ""),
                    "source": cfg["source"],
                    "lang": cfg["lang"],
                    "pub_utc": pub,
                })
                d_cnt += 1
        except Exception as e:
            print(f"[WARN] Direct RSS 스킵 ({cfg['source']}): {e}", flush=True)

    items.sort(key=lambda x: x["pub_utc"], reverse=True)
    seen, unique = set(), []
    for it in items:
        k = norm_key(it["title"])
        if k and k not in seen:
            seen.add(k)
            unique.append(it)
    print(f"[2/4] 수집 완료 (Google {g_cnt}건 + 직접RSS {d_cnt}건 -> 중복제거 {len(unique)}건)", flush=True)
    return unique


def translate_one(text: str, tr: GoogleTranslator) -> str:
    try:
        r = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "en", "tl": "ko", "dt": "t", "q": text},
            headers={"User-Agent": HEADERS["User-Agent"]},
            timeout=5,
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and data and isinstance(data[0], list):
                translated = "".join(seg[0] for seg in data[0] if seg and seg[0]).strip()
                if translated and translated.lower() != text.lower():
                    return translated
    except Exception:
        pass

    try:
        res = run_with_timeout(6, tr.translate, text)
        if res and res.strip():
            return res.strip()
    except Exception:
        pass

    return text


def batch_translate(titles: list[str]) -> list[str]:
    if not titles:
        return []
    tr = GoogleTranslator(source="en", target="ko")
    out = []
    ok_cnt = 0
    for title in titles:
        ko = translate_one(title, tr)
        if ko != title:
            ok_cnt += 1
        for w, f in GLOSSARY.items():
            ko = ko.replace(w, f)
        out.append(ko)
        time.sleep(0.12)
    print(f"[번역] 영어 헤드라인 {ok_cnt}/{len(titles)}건 한글 번역 완료", flush=True)
    return out


def gauge_smooth(raw_sum: float, n_articles: int, scale: float) -> int:
    # 기사 수 증가에 따른 100점 포화 방지 (sqrt 정규화 + tanh 포화 완충)
    norm = raw_sum / math.sqrt(max(n_articles, 20))
    t = math.tanh(norm / scale)
    score = 35.0 + (63.0 * t if t >= 0 else 35.0 * t)
    return int(max(0, min(100, round(score))))


def analyze_news(macro_snapshot: dict, prev_news: dict | None = None) -> dict:
    articles = collect_news()
    if not articles and prev_news:
        print("[WARN] 신규 뉴스 0건 -> 기존 뉴스 데이터 유지", flush=True)
        return prev_news

    now = datetime.now(timezone.utc)
    analyzed = []

    for art in articles:
        txt = art["title"].lower()
        lang = art["lang"]
        age_h = max(0.0, (now - art["pub_utc"]).total_seconds() / 3600.0)
        decay = 1.0 if age_h <= 12 else (0.7 if age_h <= 36 else 0.4)

        cat_scores = {"macro": 0.0, "policy": 0.0, "semi_ai": 0.0}
        for ck, cdata in RISK_LEXICON.items():
            for kw, w in cdata[lang].items():
                if kw in txt:
                    cat_scores[ck] += w * decay

        raw = sum(cat_scores.values())
        if raw > 0 and any(m in txt for m in RELIEF_MODIFIERS[lang]):
            raw *= 0.4
            cat_scores = {k: (v * 0.4 if v > 0 else v) for k, v in cat_scores.items()}

        matched_syms, matched_groups = [], set()
        for item in UNIVERSE:
            if any(al in txt for al in item["aliases"]):
                matched_syms.append(item["symbol"])
                matched_groups.add(item["group"])

        pcat = max(cat_scores, key=lambda k: abs(cat_scores[k]))
        if cat_scores[pcat] == 0:
            pcat = "general"

        analyzed.append({
            **art,
            "risk_score": round(raw, 1),
            "cat_scores": cat_scores,
            "category": RISK_LEXICON.get(pcat, {}).get("name", "시장 일반"),
            "symbols": matched_syms[:6],
            "groups": list(matched_groups),
        })

    n_art = len(analyzed)
    overall = gauge_smooth(sum(a["risk_score"] for a in analyzed), n_art, scale=28.0)
    level = "위험" if overall >= 75 else ("경계" if overall >= 58 else ("주의" if overall >= 38 else "안정"))
    color = "#ef4444" if overall >= 75 else ("#f97316" if overall >= 58 else ("#eab308" if overall >= 38 else "#22c55e"))

    cat_gauges = {
        ck: {
            "name": cdata["name"],
            "score": gauge_smooth(sum(a["cat_scores"][ck] for a in analyzed), n_art, scale=16.0),
        }
        for ck, cdata in RISK_LEXICON.items()
    }

    top_risks = sorted([a for a in analyzed if a["risk_score"] > 1], key=lambda x: x["risk_score"], reverse=True)[:10]
    top_pos = sorted([a for a in analyzed if a["risk_score"] < -1], key=lambda x: x["risk_score"])[:8]

    if not top_risks and analyzed:
        top_risks = analyzed[:6]
    if not top_pos and analyzed:
        pos_fallback = [a for a in analyzed if a not in top_risks][:6]
        top_pos = pos_fallback or analyzed[:6]

    en_sel, seen_en = [], set()
    for a in (top_risks + top_pos):
        if a["lang"] == "en" and id(a) not in seen_en:
            seen_en.add(id(a))
            en_sel.append(a)
    for art, ko in zip(en_sel, batch_translate([a["title"] for a in en_sel])):
        art["title_ko"] = ko

    ticker_news, group_news = {}, {}
    for a in analyzed:
        for s in a["symbols"]:
            ticker_news.setdefault(s, {"score": 0.0, "count": 0, "top_headline": ""})
            ticker_news[s]["score"] += a["risk_score"]
            ticker_news[s]["count"] += 1
            if not ticker_news[s]["top_headline"]:
                ticker_news[s]["top_headline"] = a.get("title_ko", a["title"])
        for g in a["groups"]:
            group_news[g] = group_news.get(g, 0.0) + a["risk_score"]

    # 종목·섹터 뉴스 점수도 완만하게 압축 (과도한 확률 쏠림 방지)
    for s, info in ticker_news.items():
        info["score"] = round(30.0 * math.tanh(info["score"] / 35.0), 1)
    for g, val in list(group_news.items()):
        group_news[g] = round(30.0 * math.tanh(val / 60.0), 1)

    top_cat = max(cat_gauges.values(), key=lambda x: x["score"])
    risk_cnt = sum(1 for a in analyzed if a["risk_score"] > 1)
    pos_cnt = sum(1 for a in analyzed if a["risk_score"] < -1)

    briefing = [
        f"글로벌 거시 환경은 '{macro_snapshot['regime_label']}'({macro_snapshot['regime_score']}점) 국면이며, 미 10년물 {macro_snapshot['indicators']['US10Y']['val']}% · VIX {macro_snapshot['indicators']['VIX']['val']} · 원/달러 {macro_snapshot['indicators']['USDKRW']['val']}원 흐름입니다.",
        f"뉴스 레이더 종합 위험도는 {overall}점({level})으로, 현재 '{top_cat['name']}'({top_cat['score']}점) 부문의 경계감이 가장 높습니다.",
        f"최근 96시간 기사 {n_art}건 중 주요 악재 {risk_cnt}건, 호재 {pos_cnt}건이 감지되었습니다."
        + (f" 핵심 헤드라인: \"{top_risks[0].get('title_ko', top_risks[0]['title'])}\"" if top_risks else " 뚜렷한 돌발 대형 악재는 없습니다."),
    ]

    def ser(a):
        return {
            "title_ko": a.get("title_ko", a["title"]),
            "title_orig": a["title"] if a["lang"] == "en" else "",
            "source": a["source"],
            "link": a["link"],
            "published_kst": a["pub_utc"].astimezone(KST).strftime("%m/%d %H:%M"),
            "risk_score": a["risk_score"],
            "category": a["category"],
            "symbols": a["symbols"],
        }

    return {
        "updated_at_kst": datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"),
        "analyzed_count": n_art,
        "overall": {"score": overall, "level": level, "color": color},
        "briefing": briefing,
        "categories": cat_gauges,
        "ticker_news": ticker_news,
        "group_news": group_news,
        "top_risks": [ser(a) for a in top_risks],
        "top_positives": [ser(a) for a in top_pos],
    }


def _to_date(val) -> date | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, pd.Timestamp):
        return val.date()
    try:
        ts = pd.to_datetime(val, errors="coerce")
        return None if pd.isna(ts) else ts.date()
    except Exception:
        return None


def extract_earnings_date(cal) -> date | None:
    if cal is None:
        return None
    raw_val = None
    if isinstance(cal, dict):
        raw_val = cal.get("Earnings Date")
    elif isinstance(cal, pd.DataFrame) and not cal.empty:
        if "Earnings Date" in cal.index:
            raw_val = cal.loc["Earnings Date"].values.tolist()
        elif "Earnings Date" in cal.columns:
            raw_val = cal["Earnings Date"].values.tolist()

    if raw_val is None:
        return None
    if isinstance(raw_val, (list, tuple, np.ndarray, pd.Series)):
        dates = [d for d in (_to_date(x) for x in raw_val) if d is not None]
        return min(dates) if dates else None
    return _to_date(raw_val)


def collect_upcoming_events() -> list[dict]:
    print("[3/4] 글로벌 핵심 실적·이벤트 D-Day 수집 시작...", flush=True)
    today_kst = datetime.now(KST).date()
    events = []

    for ev in MANUAL_EVENTS:
        d = _to_date(ev.get("date"))
        if d is None or d < today_kst - timedelta(days=1) or d > today_kst + timedelta(days=90):
            continue
        events.append({
            "date": d.strftime("%Y-%m-%d"),
            "title": str(ev.get("title", "")).strip(),
            "category": str(ev.get("category", "거시")),
            "impact": str(ev.get("impact", "high")),
            "symbols": list(ev.get("symbols", [])),
            "source": "manual",
        })

    t_start = time.time()
    for item in EARNINGS_WATCH:
        if time.time() - t_start > 25:
            print("[WARN] 실적 일정 수집 시간 예산 초과 -> 나머지 스킵", flush=True)
            break
        sym = item["symbol"]
        try:
            cal = run_with_timeout(5, lambda s=sym: yf.Ticker(s).calendar)
            ed = extract_earnings_date(cal)
            if ed and today_kst - timedelta(days=1) <= ed <= today_kst + timedelta(days=75):
                events.append({
                    "date": ed.strftime("%Y-%m-%d"),
                    "title": f"{item['name']}({sym}) 실적 발표",
                    "category": "실적",
                    "impact": "high" if sym in ("NVDA", "TSM", "ASML", "MSFT", "AAPL") else "mid",
                    "symbols": [sym],
                    "source": "auto",
                })
        except Exception as e:
            print(f"[WARN] 실적 일정 스킵 ({sym}): {e}", flush=True)

    events.sort(key=lambda x: (x["date"], x["title"]))
    print(f"[3/4] 예정 이벤트 {len(events)}건 확보", flush=True)
    return events


def append_macro_news_history(macro_snap: dict, news_data: dict):
    today_str = datetime.now(KST).strftime("%Y-%m-%d")
    cats = news_data.get("categories", {})
    row = {
        "date": today_str,
        "regime_score": macro_snap.get("regime_score"),
        "news_risk_score": news_data.get("overall", {}).get("score"),
        "news_macro_score": cats.get("macro", {}).get("score"),
        "news_policy_score": cats.get("policy", {}).get("score"),
        "news_semi_score": cats.get("semi_ai", {}).get("score"),
        "analyzed_count": news_data.get("analyzed_count", 0),
    }
    if os.path.exists(HISTORY_CSV_PATH):
        try:
            df = pd.read_csv(HISTORY_CSV_PATH)
            df = df[df["date"] != today_str]
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        except Exception:
            df = pd.DataFrame([row])
    else:
        df = pd.DataFrame([row])
    df.sort_values("date").to_csv(HISTORY_CSV_PATH, index=False)


def run_macro_news():
    t0 = time.time()
    prev_news = load_previous_news()
    _, macro_snap = build_macro_dataset()
    news_data = analyze_news(macro_snap, prev_news=prev_news)
    events_data = collect_upcoming_events()
    payload = sanitize({"macro": macro_snap, "news": news_data, "events": events_data})
    with open(NEWS_MACRO_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    append_macro_news_history(macro_snap, news_data)
    print(
        f"[4/4] 거시({macro_snap['regime_label']}) + 뉴스({news_data['analyzed_count']}건, {news_data['overall']['score']}점) + 이벤트({len(events_data)}건) 완료 ({time.time() - t0:.1f}초)",
        flush=True,
    )


if __name__ == "__main__":
    run_macro_news()
