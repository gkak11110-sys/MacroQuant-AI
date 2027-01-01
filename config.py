from datetime import timedelta, timezone

KST = timezone(timedelta(hours=9))
DATA_DIR = "data"

# 예측 기간 (거래일 기준: 단기 1주 / 중기 1개월 / 장기 1분기)
HORIZONS = {
    "day1": {"days": 1, "label": "익일 (1거래일)", "news_weight": 1.35, "macro_weight": 0.2},
    "short": {"days": 5, "label": "단기 (5거래일)", "news_weight": 1.0, "macro_weight": 0.4},
    "mid": {"days": 20, "label": "중기 (20거래일)", "news_weight": 0.45, "macro_weight": 0.75},
    "long": {"days": 60, "label": "장기 (60거래일)", "news_weight": 0.15, "macro_weight": 1.0},
}

# 실시간 시장 거시지표 (yfinance)
MACRO_TICKERS = {
    "ewy": "EWY",
    "tnx": "^TNX",        # 미국 10년물 국채금리
    "vix": "^VIX",        # 공포지수 VIX
    "dxy": "DX-Y.NYB",    # 달러인덱스
    "krw": "KRW=X",       # 원/달러 환율
    "sox": "^SOX",        # 필라델피아 반도체지수
    "oil": "CL=F",        # WTI 유가
    "spy": "^GSPC",       # S&P 500
    "ixic": "^IXIC",      # 나스닥 종합
    "ks11": "^KS11",      # 코스피
    "nvda": "NVDA",       # 글로벌 AI 반도체 선행 대장주
}

# FRED 공식 거시통계 (API 키 불필요, publish_lag_days로 미래참조 편향 차단)
FRED_SERIES = {
    "t10y2y": {"id": "T10Y2Y", "lag_days": 2, "yoy": False, "name": "미국 장단기 금리차(10Y-2Y)"},
    "hy_spread": {"id": "BAMLH0A0HYM2", "lag_days": 3, "yoy": False, "name": "미국 하이일드 스프레드"},
    "fedfunds": {"id": "FEDFUNDS", "lag_days": 35, "yoy": False, "name": "미국 기준금리"},
    "cpi_yoy": {"id": "CPIAUCSL", "lag_days": 45, "yoy": True, "name": "미국 CPI 물가상승률(YoY)"},
    "unrate": {"id": "UNRATE", "lag_days": 35, "yoy": False, "name": "미국 실업률"},
}

# 93개 풀밸류체인 종목 사전 (market: US/KR, group: 섹터 분류, aliases: 뉴스 매칭용)
UNIVERSE = [
    # ── 1. 미국 지수 & 핵심 섹터 ETF (9) ──
    {"symbol": "SPY", "name": "S&P 500 ETF (SPY)", "market": "US", "group": "지수·ETF", "aliases": ["s&p 500", "s&p500", "spy"]},
    {"symbol": "QQQ", "name": "나스닥 100 ETF (QQQ)", "market": "US", "group": "지수·ETF", "aliases": ["나스닥", "nasdaq", "qqq"]},
    {"symbol": "SOXX", "name": "필라델피아 반도체 (SOXX)", "market": "US", "group": "지수·ETF", "aliases": ["필라델피아 반도체", "soxx", "semiconductor etf"]},
    {"symbol": "SMH", "name": "반에크 반도체 (SMH)", "market": "US", "group": "지수·ETF", "aliases": ["smh", "반도체 etf"]},
    {"symbol": "IWM", "name": "러셀 2000 (IWM)", "market": "US", "group": "지수·ETF", "aliases": ["러셀", "russell 2000", "iwm"]},
    {"symbol": "XLK", "name": "미국 기술주 (XLK)", "market": "US", "group": "지수·ETF", "aliases": ["기술주", "tech sector", "xlk"]},
    {"symbol": "XLU", "name": "미국 유틸리티·전력 (XLU)", "market": "US", "group": "지수·ETF", "aliases": ["유틸리티", "전력", "xlu"]},
    {"symbol": "TLT", "name": "미국 장기국채 20년+ (TLT)", "market": "US", "group": "지수·ETF", "aliases": ["국채", "treasury", "tlt"]},
    {"symbol": "GLD", "name": "금 현물 ETF (GLD)", "market": "US", "group": "지수·ETF", "aliases": ["금값", "gold", "gld"]},

    # ── 2. 한국 핵심 지수·반도체 ETF (6) ──
    {"symbol": "069500.KS", "name": "KODEX 200", "market": "KR", "group": "지수·ETF", "aliases": ["코스피", "kospi", "kodex 200"]},
    {"symbol": "229200.KS", "name": "KODEX 코스닥150", "market": "KR", "group": "지수·ETF", "aliases": ["코스닥", "kosdaq"]},
    {"symbol": "091160.KS", "name": "KODEX 반도체", "market": "KR", "group": "지수·ETF", "aliases": ["국내 반도체", "반도체주"]},
    {"symbol": "381180.KS", "name": "TIGER 미국필라델피아반도체", "market": "KR", "group": "지수·ETF", "aliases": ["필라델피아 반도체"]},
    {"symbol": "360750.KS", "name": "TIGER 미국S&P500", "market": "KR", "group": "지수·ETF", "aliases": ["s&p500", "미국 증시"]},
    {"symbol": "133690.KS", "name": "TIGER 미국나스닥100", "market": "KR", "group": "지수·ETF", "aliases": ["나스닥", "미국 기술주"]},

    # ── 3. 미국 빅테크 · AI 소프트웨어 (12) ──
    {"symbol": "MSFT", "name": "마이크로소프트", "market": "US", "group": "빅테크·AI", "aliases": ["마이크로소프트", "microsoft", "msft", "azure"]},
    {"symbol": "AAPL", "name": "애플", "market": "US", "group": "빅테크·AI", "aliases": ["애플", "apple", "aapl", "iphone"]},
    {"symbol": "GOOGL", "name": "알파벳 (구글)", "market": "US", "group": "빅테크·AI", "aliases": ["구글", "알파벳", "google", "alphabet", "googl"]},
    {"symbol": "AMZN", "name": "아마존", "market": "US", "group": "빅테크·AI", "aliases": ["아마존", "amazon", "amzn", "aws"]},
    {"symbol": "META", "name": "메타", "market": "US", "group": "빅테크·AI", "aliases": ["메타", "meta", "facebook"]},
    {"symbol": "TSLA", "name": "테슬라", "market": "US", "group": "빅테크·AI", "aliases": ["테슬라", "tesla", "tsla"]},
    {"symbol": "PLTR", "name": "팔란티어", "market": "US", "group": "빅테크·AI", "aliases": ["팔란티어", "palantir", "pltr"]},
    {"symbol": "ORCL", "name": "오라클", "market": "US", "group": "빅테크·AI", "aliases": ["오라클", "oracle", "orcl"]},
    {"symbol": "CRM", "name": "세일즈포스", "market": "US", "group": "빅테크·AI", "aliases": ["세일즈포스", "salesforce", "crm"]},
    {"symbol": "NOW", "name": "서비스나우", "market": "US", "group": "빅테크·AI", "aliases": ["서비스나우", "servicenow"]},
    {"symbol": "NFLX", "name": "넷플릭스", "market": "US", "group": "빅테크·AI", "aliases": ["넷플릭스", "netflix", "nflx"]},
    {"symbol": "IBM", "name": "IBM", "market": "US", "group": "빅테크·AI", "aliases": ["ibm"]},

    # ── 4. 미국 반도체 코어 · 팹리스 · 메모리 · 파운드리 (15) ──
    {"symbol": "NVDA", "name": "엔비디아", "market": "US", "group": "반도체 코어", "aliases": ["엔비디아", "nvidia", "nvda", "blackwell", "rubin"]},
    {"symbol": "AMD", "name": "AMD", "market": "US", "group": "반도체 코어", "aliases": ["amd", "mi300", "mi350"]},
    {"symbol": "AVGO", "name": "브로드컴", "market": "US", "group": "반도체 코어", "aliases": ["브로드컴", "broadcom", "avgo"]},
    {"symbol": "TSM", "name": "TSMC", "market": "US", "group": "반도체 코어", "aliases": ["tsmc", "대만 반도체", "cowos"]},
    {"symbol": "MU", "name": "마이크론", "market": "US", "group": "반도체 코어", "aliases": ["마이크론", "micron", "hbm"]},
    {"symbol": "INTC", "name": "인텔", "market": "US", "group": "반도체 코어", "aliases": ["인텔", "intel", "intc"]},
    {"symbol": "QCOM", "name": "퀄컴", "market": "US", "group": "반도체 코어", "aliases": ["퀄컴", "qualcomm", "qcom"]},
    {"symbol": "MRVL", "name": "마벨 테크놀로지", "market": "US", "group": "반도체 코어", "aliases": ["마벨", "marvell", "mrvl"]},
    {"symbol": "ARM", "name": "ARM 홀딩스", "market": "US", "group": "반도체 코어", "aliases": ["arm holdings", "arm"]},
    {"symbol": "TXN", "name": "텍사스 인스트루먼트", "market": "US", "group": "반도체 코어", "aliases": ["texas instruments", "txn"]},
    {"symbol": "ADI", "name": "아날로그 디바이스", "market": "US", "group": "반도체 코어", "aliases": ["analog devices", "adi"]},
    {"symbol": "NXPI", "name": "NXP 반도체", "market": "US", "group": "반도체 코어", "aliases": ["nxp", "nxpi"]},
    {"symbol": "ON", "name": "온세미컨덕터", "market": "US", "group": "반도체 코어", "aliases": ["onsemi", "온세미"]},
    {"symbol": "WDC", "name": "웨스턴디지털", "market": "US", "group": "반도체 코어", "aliases": ["웨스턴디지털", "western digital", "wdc", "nand"]},
    {"symbol": "STX", "name": "씨게이트", "market": "US", "group": "반도체 코어", "aliases": ["씨게이트", "seagate", "stx"]},

    # ── 5. 글로벌 반도체 장비 · EDA · 후공정(OSAT) 협력사 (10) ──
    {"symbol": "ASML", "name": "ASML", "market": "US", "group": "장비·소부장", "aliases": ["asml", "euv", "노광장비"]},
    {"symbol": "AMAT", "name": "어플라이드 머티어리얼즈", "market": "US", "group": "장비·소부장", "aliases": ["어플라이드", "applied materials", "amat"]},
    {"symbol": "LRCX", "name": "램리서치", "market": "US", "group": "장비·소부장", "aliases": ["램리서치", "lam research", "lrcx"]},
    {"symbol": "KLAC", "name": "KLA", "market": "US", "group": "장비·소부장", "aliases": ["kla", "klac"]},
    {"symbol": "SNPS", "name": "시높시스 (EDA)", "market": "US", "group": "장비·소부장", "aliases": ["시높시스", "synopsys", "snps"]},
    {"symbol": "CDNS", "name": "케이던스 (EDA)", "market": "US", "group": "장비·소부장", "aliases": ["케이던스", "cadence", "cdns"]},
    {"symbol": "TER", "name": "테라다인 (테스트)", "market": "US", "group": "장비·소부장", "aliases": ["테라다인", "teradyne"]},
    {"symbol": "ONTO", "name": "온토 이노베이션 (계측)", "market": "US", "group": "장비·소부장", "aliases": ["onto innovation", "온토"]},
    {"symbol": "AMKR", "name": "앰코 테크놀로지 (OSAT)", "market": "US", "group": "장비·소부장", "aliases": ["앰코", "amkor", "amkr"]},
    {"symbol": "MPWR", "name": "모놀리식 파워 (전력반도체)", "market": "US", "group": "장비·소부장", "aliases": ["monolithic power", "mpwr"]},

    # ── 6. AI 서버 · 네트워킹 · 데이터센터 전력/냉각 협력사 (11) ──
    {"symbol": "ANET", "name": "아리스타 네트웍스", "market": "US", "group": "AI인프라·전력", "aliases": ["아리스타", "arista", "anet"]},
    {"symbol": "SMCI", "name": "슈퍼마이크로", "market": "US", "group": "AI인프라·전력", "aliases": ["슈퍼마이크로", "super micro", "smci"]},
    {"symbol": "VRT", "name": "버티브 (액체냉각)", "market": "US", "group": "AI인프라·전력", "aliases": ["버티브", "vertiv", "vrt", "액체냉각"]},
    {"symbol": "ETN", "name": "이튼 (전력관리)", "market": "US", "group": "AI인프라·전력", "aliases": ["이튼", "eaton"]},
    {"symbol": "CEG", "name": "컨스텔레이션 에너지 (원전)", "market": "US", "group": "AI인프라·전력", "aliases": ["컨스텔레이션", "constellation energy", "ceg", "원전"]},
    {"symbol": "VST", "name": "비스트라 에너지 (전력)", "market": "US", "group": "AI인프라·전력", "aliases": ["비스트라", "vistra", "vst"]},
    {"symbol": "DELL", "name": "델 테크놀로지스 (AI서버)", "market": "US", "group": "AI인프라·전력", "aliases": ["dell", "델 테크놀로지"]},
    {"symbol": "HPE", "name": "휴렛팩커드 엔터프라이즈", "market": "US", "group": "AI인프라·전력", "aliases": ["hpe", "hewlett packard"]},
    {"symbol": "COHR", "name": "코히런트 (광트랜시버)", "market": "US", "group": "AI인프라·전력", "aliases": ["코히런트", "coherent", "cohr"]},
    {"symbol": "EQIX", "name": "에퀴닉스 (데이터센터)", "market": "US", "group": "AI인프라·전력", "aliases": ["에퀴닉스", "equinix", "데이터센터"]},
    {"symbol": "DLR", "name": "디지털 리얼티 (데이터센터)", "market": "US", "group": "AI인프라·전력", "aliases": ["디지털 리얼티", "digital realty"]},

    # ── 7. 한국 반도체 코어 · AI 빅테크 · 핵심 부품 (8) ──
    {"symbol": "005930.KS", "name": "삼성전자", "market": "KR", "group": "반도체 코어", "aliases": ["삼성전자", "samsung", "hbm", "파운드리"]},
    {"symbol": "000660.KS", "name": "SK하이닉스", "market": "KR", "group": "반도체 코어", "aliases": ["하이닉스", "sk hynix", "hynix", "hbm"]},
    {"symbol": "402340.KS", "name": "SK스퀘어", "market": "KR", "group": "반도체 코어", "aliases": ["sk스퀘어", "하이닉스"]},
    {"symbol": "035420.KS", "name": "NAVER", "market": "KR", "group": "빅테크·AI", "aliases": ["네이버", "naver"]},
    {"symbol": "035720.KS", "name": "카카오", "market": "KR", "group": "빅테크·AI", "aliases": ["카카오", "kakao"]},
    {"symbol": "009150.KS", "name": "삼성전기 (MLCC·기판)", "market": "KR", "group": "장비·소부장", "aliases": ["삼성전기", "mlcc", "fc-bga"]},
    {"symbol": "011070.KS", "name": "LG이노텍", "market": "KR", "group": "장비·소부장", "aliases": ["lg이노텍", "애플"]},
    {"symbol": "000150.KS", "name": "두산 (AI CCL 동박적층판)", "market": "KR", "group": "장비·소부장", "aliases": ["두산", "ccl", "엔비디아"]},

    # ── 8. 한국 반도체 소부장 협력업체 (장비·소재·부품·후공정·디자인하우스, 17) ──
    {"symbol": "042700.KS", "name": "한미반도체 (TC본더)", "market": "KR", "group": "장비·소부장", "aliases": ["한미반도체", "tc본더", "hbm"]},
    {"symbol": "007660.KS", "name": "이수페타시스 (AI MLB기판)", "market": "KR", "group": "장비·소부장", "aliases": ["이수페타시스", "mlb", "기판"]},
    {"symbol": "353200.KS", "name": "대덕전자 (패키지기판)", "market": "KR", "group": "장비·소부장", "aliases": ["대덕전자", "fc-bga"]},
    {"symbol": "058470.KQ", "name": "리노공업 (테스트 소켓)", "market": "KR", "group": "장비·소부장", "aliases": ["리노공업", "테스트 소켓"]},
    {"symbol": "039030.KQ", "name": "이오테크닉스 (레이저 장비)", "market": "KR", "group": "장비·소부장", "aliases": ["이오테크닉스", "레이저"]},
    {"symbol": "089030.KQ", "name": "테크윙 (HBM 큐브프로버)", "market": "KR", "group": "장비·소부장", "aliases": ["테크윙", "큐브프로버"]},
    {"symbol": "403870.KQ", "name": "HPSP (고압수소어닐링)", "market": "KR", "group": "장비·소부장", "aliases": ["hpsp", "전공정"]},
    {"symbol": "036930.KQ", "name": "주성엔지니어링 (ALD 증착)", "market": "KR", "group": "장비·소부장", "aliases": ["주성엔지니어링", "증착"]},
    {"symbol": "240810.KQ", "name": "원익IPS (전공정 장비)", "market": "KR", "group": "장비·소부장", "aliases": ["원익ips", "삼성전자"]},
    {"symbol": "084370.KQ", "name": "유진테크 (LPCVD 장비)", "market": "KR", "group": "장비·소부장", "aliases": ["유진테크"]},
    {"symbol": "031980.KQ", "name": "피에스케이홀딩스 (후공정)", "market": "KR", "group": "장비·소부장", "aliases": ["피에스케이", "후공정"]},
    {"symbol": "140860.KQ", "name": "파크시스템스 (원자현미경)", "market": "KR", "group": "장비·소부장", "aliases": ["파크시스템스"]},
    {"symbol": "357780.KQ", "name": "솔브레인 (식각액 소재)", "market": "KR", "group": "장비·소부장", "aliases": ["솔브레인", "반도체 소재"]},
    {"symbol": "005290.KQ", "name": "동진쎄미켐 (포토레지스트)", "market": "KR", "group": "장비·소부장", "aliases": ["동진쎄미켐", "포토레지스트"]},
    {"symbol": "064760.KQ", "name": "티씨케이 (SiC 링)", "market": "KR", "group": "장비·소부장", "aliases": ["티씨케이", "식각"]},
    {"symbol": "166090.KQ", "name": "하나머티리얼즈 (실리콘 부품)", "market": "KR", "group": "장비·소부장", "aliases": ["하나머티리얼즈"]},
    {"symbol": "101490.KQ", "name": "에스앤에스텍 (EUV 블랭크마스크)", "market": "KR", "group": "장비·소부장", "aliases": ["에스앤에스텍", "euv"]},
    {"symbol": "399720.KQ", "name": "가온칩스 (디자인하우스)", "market": "KR", "group": "장비·소부장", "aliases": ["가온칩스", "arm", "디자인하우스"]},

    # ── 9. 한국 AI 데이터센터 전력기기 협력업체 (5) ──
    {"symbol": "267260.KS", "name": "HD현대일렉트릭 (변압기)", "market": "KR", "group": "AI인프라·전력", "aliases": ["hd현대일렉트릭", "변압기", "전력기기"]},
    {"symbol": "298040.KS", "name": "효성중공업 (전력·변압기)", "market": "KR", "group": "AI인프라·전력", "aliases": ["효성중공업", "변압기", "전력"]},
    {"symbol": "010120.KS", "name": "LS ELECTRIC (배전반)", "market": "KR", "group": "AI인프라·전력", "aliases": ["ls electric", "ls일렉트릭", "배전"]},
    {"symbol": "103590.KS", "name": "일진전기 (전선·변압기)", "market": "KR", "group": "AI인프라·전력", "aliases": ["일진전기", "전선", "변압기"]},
    {"symbol": "033100.KQ", "name": "제룡전기 (변압기)", "market": "KR", "group": "AI인프라·전력", "aliases": ["제룡전기", "변압기"]},
]
