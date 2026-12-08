"""Daily prices + support/resistance levels."""
import pandas as pd
import yfinance as yf


def daily(tickers: list[str], period: str = "6mo") -> pd.DataFrame:
    d = yf.download(tickers, period=period, interval="1d", progress=False, auto_adjust=True, group_by="ticker")
    frames = []
    for t in tickers:
        x = d[t].dropna(subset=["Close"]).copy()
        x["ticker"] = t
        frames.append(x.reset_index().rename(columns=str.lower))
    return pd.concat(frames, ignore_index=True)


def levels(px: pd.DataFrame) -> dict:
    """Classic floor pivots from the last session + 20-day swing high/low."""
    last = px.iloc[-1]
    p = (last.high + last.low + last.close) / 3
    w = px.tail(20)
    return {
        "pivot": p,
        "r1": 2 * p - last.low, "s1": 2 * p - last.high,
        "r2": p + (last.high - last.low), "s2": p - (last.high - last.low),
        "swing_high_20d": w.high.max(), "swing_low_20d": w.low.min(),
    }
