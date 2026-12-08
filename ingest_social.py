"""Social post ingestion.

Primary path: Apify actors (cheerio-scraper for static pages / JSON, web-scraper for
JS-rendered Futu pages). Fallback (no APIFY_TOKEN): the same pages fetched directly with
requests, so the pipeline can be run and tested without an Apify account.

Every post is normalised to:
    exchange, ticker, source, ts_utc, text, likes, reposts, views, author_followers, url
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from bs4 import BeautifulSoup

from . import config

H = {"User-Agent": config.USER_AGENT}
KST = timezone(timedelta(hours=9))


def _cutoff() -> datetime:
    return datetime.now(timezone.utc) - timedelta(days=config.LOOKBACK_DAYS)


def _to_int(x) -> int:
    if x is None:
        return 0
    s = str(x).strip().upper().replace(",", "")
    m = re.match(r"([\d.]+)\s*([KM]?)", s)
    if not m:
        return 0
    v = float(m.group(1))
    return int(v * {"K": 1e3, "M": 1e6}.get(m.group(2), 1))


# --------------------------------------------------------------------------- Naver (KRX)
NAVER_API = "https://m.stock.naver.com/front-api/discussion/list"


def _naver_code(ticker: dict, exchange: str) -> tuple[str, str]:
    return ("domesticStock", ticker["ticker"][:6]) if exchange == "KRX" else ("foreignStock", ticker["ticker"])


def _naver_rows(ticker: dict, posts: list, exchange: str = "KRX") -> list:
    rows = []
    for p in posts:
        if p.get("postType") != "normal":  # drop auto-generated news/price items
            continue
        # writtenAt is local Korea time without offset -> convert to UTC
        ts = datetime.fromisoformat(p["writtenAt"]).replace(tzinfo=KST).astimezone(timezone.utc)
        text = f'{p.get("title", "")} {p.get("contentSwReplacedButImg", "")}'.strip()
        rows.append(dict(
            exchange=exchange, ticker=ticker["ticker"], source="naver_board", ts_utc=ts, text=text,
            likes=p.get("recommendCount", 0) or 0, reposts=0, views=p.get("viewCount", 0) or 0,
            author_followers=0,  # Naver board does not expose follower counts
            url=f'https://m.stock.naver.com/discussion/{p["id"]}',
        ))
    return rows


def naver_direct(ticker: dict, exchange: str = "KRX") -> list:
    dtype, code = _naver_code(ticker, exchange)
    rows, offset = [], None
    for _ in range(config.NAVER_PAGES):
        params = dict(discussionType=dtype, itemCode=code, pageSize=config.NAVER_PAGE_SIZE,
                      isHolderOnly="false", excludesItemNews="false", isItemNewsOnly="false",
                      isCleanbotPassedOnly="false")
        if offset:
            params["offset"] = offset
        r = requests.get(NAVER_API, params=params, headers=H, timeout=20)
        r.raise_for_status()
        res = r.json()["result"]
        posts = res["posts"]
        rows += _naver_rows(ticker, posts, exchange)
        offset = res.get("lastOffset")
        oldest = min((p["writtenAt"] for p in posts), default=None)
        if not posts or not offset or datetime.fromisoformat(oldest).replace(tzinfo=KST) < _cutoff():
            break
        time.sleep(0.4)
    return rows


# --------------------------------------------------------------------------- Telegram
def _parse_tg_html(html: str, channel: str) -> list:
    s = BeautifulSoup(html, "html.parser")
    out = []
    for w in s.select(".tgme_widget_message_wrap"):
        msg = w.select_one(".tgme_widget_message")
        t = w.select_one("time")
        if not msg or not t or not t.get("datetime"):
            continue
        txt = w.select_one(".tgme_widget_message_text")
        views = w.select_one(".tgme_widget_message_views")
        out.append(dict(
            post_id=int(msg["data-post"].split("/")[-1]),
            ts_utc=datetime.fromisoformat(t["datetime"]).astimezone(timezone.utc),
            text=txt.get_text(" ", strip=True) if txt else "",
            views=_to_int(views.get_text()) if views else 0,
            reactions=sum(_to_int(x.get_text()) for x in w.select(".tgme_reaction")),
            url=f"https://t.me/{msg['data-post']}",
        ))
    return out


def _tg_subscribers(html: str) -> int:
    s = BeautifulSoup(html, "html.parser")
    for c in s.select(".tgme_channel_info_counter"):
        if "subscriber" in c.get_text():
            return _to_int(c.select_one(".counter_value").get_text())
    return 0


def telegram_direct(channel: str) -> tuple[list, int]:
    """Walk a public channel's web preview back until LOOKBACK_DAYS is covered."""
    posts, before, subs = [], None, 0
    for _ in range(config.TELEGRAM_PAGES):
        url = f"https://t.me/s/{channel}" + (f"?before={before}" if before else "")
        r = requests.get(url, headers=H, timeout=20)
        if r.status_code != 200:
            break
        subs = subs or _tg_subscribers(r.text)
        page = _parse_tg_html(r.text, channel)
        if not page:
            break
        posts += page
        before = min(p["post_id"] for p in page)
        if min(p["ts_utc"] for p in page) < _cutoff():
            break
        time.sleep(0.4)
    return posts, subs


def _match_tickers(text: str, exchange: str) -> list:
    low = text.lower()
    hits = []
    for t in config.UNIVERSE[exchange]:
        for kw in t["keywords"]:
            k = kw.lower()
            # short ascii keywords need word boundaries (avoid 'aia' in 'asia')
            if k.isascii() and re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z0-9])", low):
                hits.append(t["ticker"]); break
            if not k.isascii() and k in low:
                hits.append(t["ticker"]); break
    return hits


def telegram_rows(exchange: str, channel: str, posts: list, subs: int) -> list:
    rows = []
    for p in posts:
        for tk in _match_tickers(p["text"], exchange):
            rows.append(dict(exchange=exchange, ticker=tk, source=f"telegram:{channel}", ts_utc=p["ts_utc"],
                             text=p["text"], likes=p["reactions"], reposts=0, views=p["views"],
                             author_followers=subs, url=p["url"]))
    return rows


# --------------------------------------------------------------------------- Apify
class ApifyRunner:
    def __init__(self, token: str):
        from apify_client import ApifyClient
        self.client = ApifyClient(token)
        self.actor_runs = []  # (actor_id, run_id) - reported in the submission

    def run(self, actor_id: str, run_input: dict) -> list:
        run = self.client.actor(actor_id).call(run_input=run_input, timeout_secs=900)
        self.actor_runs.append({"actor": actor_id, "run_id": run["id"]})
        return list(self.client.dataset(run["defaultDatasetId"]).iterate_items())

    # Cheerio page function returns raw body; parsing stays in Python so both paths share it.
    RAW_PAGE_FN = """async function pageFunction(context) {
        const { request, body } = context;
        return { url: request.url, label: request.userData.label || null, body: body.toString() };
    }"""

    def fetch_raw(self, urls: list[dict]) -> list:
        items = self.run(config.APIFY_CHEERIO_ACTOR, {
            "startUrls": urls,
            "pageFunction": self.RAW_PAGE_FN,
            "additionalMimeTypes": ["application/json"],
            "proxyConfiguration": {"useApifyProxy": True},
            "maxConcurrency": 5,
        })
        return items

    FUTU_PAGE_FN = """async function pageFunction(context) {
        const $ = context.jQuery;
        await context.waitFor(6000);
        for (let i = 0; i < 6; i++) { window.scrollBy(0, 3000); await context.waitFor(1500); }
        const posts = [];
        $('[class*="feed-item"], [class*="FeedItem"], [class*="post-item"]').each((_, el) => {
            const e = $(el);
            posts.push({
                text: e.find('[class*="content"], [class*="text"]').first().text().trim(),
                time: e.find('time, [class*="time"]').first().attr('datetime') || e.find('[class*="time"]').first().text().trim(),
                likes: e.find('[class*="like"]').first().text().trim(),
                comments: e.find('[class*="comment"]').first().text().trim(),
                author_followers: e.find('[class*="follower"]').first().text().trim(),
            });
        });
        return { url: context.request.url, ticker: context.request.userData.ticker, posts };
    }"""

    def futu(self, tickers: list[dict]) -> list:
        return self.run(config.APIFY_WEB_ACTOR, {
            "startUrls": [{"url": f"https://www.futunn.com/en/stock/{t['futu']}/community",
                           "userData": {"ticker": t["ticker"]}} for t in tickers],
            "pageFunction": self.FUTU_PAGE_FN,
            "proxyConfiguration": {"useApifyProxy": True},
            "injectJQuery": True,
        })


def _parse_futu_time(s: str):
    now = datetime.now(timezone.utc)
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        pass
    m = re.match(r"(\d+)\s*(min|h|hour|d|day)", s.lower())
    if m:
        n, u = int(m.group(1)), m.group(2)
        return now - (timedelta(minutes=n) if u == "min" else timedelta(hours=n) if u.startswith("h") else timedelta(days=n))
    return None


# --------------------------------------------------------------------------- orchestration
def collect() -> tuple[pd.DataFrame, dict]:
    token = os.getenv("APIFY_TOKEN", "").strip()
    meta = {"mode": "apify" if token else "direct-http", "actor_runs": [], "errors": []}
    rows: list = []
    apify = ApifyRunner(token) if token else None

    # Naver Finance discussion boards: KRX (종목토론실) and HK stocks (foreign-stock boards)
    for exch in ("KRX", "HKEX"):
        tickers = config.UNIVERSE[exch]
        if apify:
            urls = []
            for t in tickers:
                dtype, code = _naver_code(t, exch)
                urls.append({"url": f"{NAVER_API}?discussionType={dtype}&itemCode={code}&pageSize={config.NAVER_PAGE_SIZE}"
                                    f"&isHolderOnly=false&excludesItemNews=false&isItemNewsOnly=false&isCleanbotPassedOnly=false",
                             "userData": {"label": t["ticker"]}})
            for it in apify.fetch_raw(urls):
                t = next(x for x in tickers if x["ticker"] == it["label"])
                rows += _naver_rows(t, json.loads(it["body"])["result"]["posts"], exch)
        else:
            for t in tickers:
                try:
                    rows += naver_direct(t, exch)
                except Exception as e:  # keep going on a single failure
                    meta["errors"].append(f"naver {t['ticker']}: {e}")

    # Telegram (both exchanges)
    for exch, chans in config.TELEGRAM_CHANNELS.items():
        for ch in chans:
            try:
                if apify:
                    items = apify.fetch_raw([{"url": f"https://t.me/s/{ch}", "userData": {"label": ch}}])
                    html = items[0]["body"] if items else ""
                    posts, subs = _parse_tg_html(html, ch), _tg_subscribers(html)
                else:
                    posts, subs = telegram_direct(ch)
                rows += telegram_rows(exch, ch, posts, subs)
            except Exception as e:
                meta["errors"].append(f"telegram {ch}: {e}")

    # Futu community (HKEX) - JS rendered, Apify only
    if apify:
        try:
            for it in apify.futu(config.UNIVERSE["HKEX"]):
                for p in it.get("posts", []):
                    ts = _parse_futu_time(p.get("time", ""))
                    if ts and p.get("text"):
                        rows.append(dict(exchange="HKEX", ticker=it["ticker"], source="futu_community", ts_utc=ts,
                                         text=p["text"], likes=_to_int(p.get("likes")), reposts=_to_int(p.get("comments")),
                                         views=0, author_followers=_to_int(p.get("author_followers")), url=it["url"]))
        except Exception as e:
            meta["errors"].append(f"futu: {e}")
    else:
        meta["errors"].append("futu: skipped (needs APIFY_TOKEN - page is JS-rendered)")

    if apify:
        meta["actor_runs"] = apify.actor_runs
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df[df["ts_utc"] >= _cutoff()].drop_duplicates(subset=["ticker", "url"]).reset_index(drop=True)
    return df, meta
