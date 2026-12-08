"""Universe, sources and settings."""
LOOKBACK_DAYS = 10

# 5 assets per exchange. keywords are used to match social posts (EN / local language).
UNIVERSE = {
    "HKEX": [
        {"ticker": "0700.HK", "name": "Tencent", "futu": "00700-HK", "keywords": ["tencent", "騰訊", "腾讯", "0700"]},
        {"ticker": "9988.HK", "name": "Alibaba", "futu": "09988-HK", "keywords": ["alibaba", "阿里巴巴", "阿里", "9988", "baba"]},
        {"ticker": "0005.HK", "name": "HSBC", "futu": "00005-HK", "keywords": ["hsbc", "滙豐", "汇丰", "0005"]},
        {"ticker": "1299.HK", "name": "AIA", "futu": "01299-HK", "keywords": ["aia", "友邦", "1299"]},
        {"ticker": "3690.HK", "name": "Meituan", "futu": "03690-HK", "keywords": ["meituan", "美團", "美团", "3690"]},
    ],
    "KRX": [
        {"ticker": "005930.KS", "name": "Samsung Electronics", "keywords": ["samsung", "삼성전자", "삼성"]},
        {"ticker": "000660.KS", "name": "SK Hynix", "keywords": ["sk hynix", "hynix", "하이닉스"]},
        {"ticker": "035420.KS", "name": "NAVER", "keywords": ["naver", "네이버"]},
        {"ticker": "005380.KS", "name": "Hyundai Motor", "keywords": ["hyundai motor", "hyundai", "현대차", "현대자동차"]},
        {"ticker": "035720.KS", "name": "Kakao", "keywords": ["kakao", "카카오"]},
    ],
}

# Social sources: two per exchange (from the task's list).
#   KRX  -> Naver Finance discussion board (종목토론실) + Telegram public channels
#   HKEX -> Futu community (JS-rendered -> Apify web-scraper) + Telegram public channels
#           + Naver foreign-stock boards (Korean retail investors on HK names; low volume)
TELEGRAM_CHANNELS = {
    "HKEX": ["hongkongfp", "bloomberg", "futu", "hkstocknews"],
    "KRX": ["KoreaHerald", "bloomberg"],
}
TELEGRAM_PAGES = 15          # pages of ~20 posts walked back per channel
NAVER_PAGES = 150            # max pages of the Naver board per ticker (stops at the 10-day cutoff)
NAVER_PAGE_SIZE = 100

# Apify actors (public, maintained by Apify)
APIFY_CHEERIO_ACTOR = "apify/cheerio-scraper"   # static HTML / JSON (Naver API, t.me/s previews)
APIFY_WEB_ACTOR = "apify/web-scraper"           # JS-rendered pages (Futu community)

USER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
