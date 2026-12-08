"""Recent news per ticker from exa.com (complements social sentiment)."""
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import config


def collect() -> tuple[pd.DataFrame, dict]:
    key = os.getenv("EXA_API_KEY", "").strip()
    if not key:
        return pd.DataFrame(), {"exa": "skipped (no EXA_API_KEY)"}
    from exa_py import Exa
    exa = Exa(key)
    start = (datetime.now(timezone.utc) - timedelta(days=config.LOOKBACK_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows, errors = [], []
    for exch, tickers in config.UNIVERSE.items():
        for t in tickers:
            q = f"{t['name']} stock {t['ticker']} news"
            try:
                res = exa.search_and_contents(q, num_results=10, start_published_date=start,
                                              category="news", text={"max_characters": 1500})
                for r in res.results:
                    rows.append(dict(exchange=exch, ticker=t["ticker"], title=r.title or "", url=r.url,
                                     published=r.published_date, text=(r.title or "") + " " + (r.text or "")))
            except Exception as e:
                errors.append(f"{t['ticker']}: {e}")
    df = pd.DataFrame(rows)
    if not df.empty:
        df["ts_utc"] = pd.to_datetime(df["published"], utc=True, errors="coerce")
    return df, {"exa": "ok", "errors": errors}
