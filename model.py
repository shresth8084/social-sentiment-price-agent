"""Daily feature panel + n+1 price model with walk-forward (out-of-sample) validation.

Alignment (no look-ahead):
  * every post/news item is mapped to the trading session whose close it precedes,
    in the exchange's local time (HKEX close 16:00 HKT, KRX close 15:30 KST);
    items after the close roll to the next session;
  * features of session d use only items up to close(d);
  * target of session d is the next-session return close(d+1)/close(d) - 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .sentiment import engagement_weight, score

SESSION = {"HKEX": ("Asia/Hong_Kong", 16, 0), "KRX": ("Asia/Seoul", 15, 30)}
FEATURES = ["log_mentions", "social_sent", "news_sent", "news_count", "ret_1d", "ret_5d", "is_krx"]
MIN_TRAIN_DAYS = 3


def assign_session(ts_utc: pd.Series, exchange: str, sessions: pd.DatetimeIndex) -> pd.Series:
    tz, hh, mm = SESSION[exchange]
    local = pd.to_datetime(ts_utc, utc=True).dt.tz_convert(tz)
    day = local.dt.tz_localize(None).dt.normalize()
    after_close = (local.dt.hour * 60 + local.dt.minute) >= hh * 60 + mm
    day = day + pd.to_timedelta(after_close.astype(int), unit="D")
    idx = sessions.searchsorted(day.values)  # first session on/after that calendar day
    out = pd.Series(pd.NaT, index=ts_utc.index, dtype="datetime64[ns]")
    ok = idx < len(sessions)
    out[ok] = sessions[idx[ok]]
    return out


def build_panel(posts: pd.DataFrame, news: pd.DataFrame, prices: pd.DataFrame, universe: dict) -> pd.DataFrame:
    exch_of = {t["ticker"]: e for e, ts in universe.items() for t in ts}
    px = prices.copy()
    px["date"] = pd.to_datetime(px["date"]).dt.tz_localize(None).dt.normalize()
    px = px.sort_values(["ticker", "date"])
    px["ret_1d"] = px.groupby("ticker")["close"].pct_change()
    px["ret_5d"] = px.groupby("ticker")["close"].pct_change(5)
    px["target"] = px.groupby("ticker")["close"].shift(-1) / px["close"] - 1

    agg = []
    for src_df, kind in ((posts, "social"), (news, "news")):
        if src_df is None or src_df.empty:
            continue
        d = src_df.copy()
        d["sent"] = d["text"].map(score)
        if kind == "social":
            d["w"] = [engagement_weight(a, b, c, f) for a, b, c, f in
                      d[["likes", "reposts", "views", "author_followers"]].fillna(0).itertuples(index=False)]
        else:
            d["w"] = 1.0
        d = d.dropna(subset=["ts_utc"])
        parts = []
        for tk, g in d.groupby("ticker"):
            sess = pd.DatetimeIndex(px.loc[px.ticker == tk, "date"].unique()).sort_values()
            g = g.copy()
            g["date"] = assign_session(g["ts_utc"], exch_of[tk], sess)
            parts.append(g)
        d = pd.concat(parts).dropna(subset=["date"])
        g = d.groupby(["ticker", "date"]).apply(
            lambda x: pd.Series({f"{kind}_sent": np.average(x["sent"], weights=x["w"]), f"{kind}_n": len(x)}))
        agg.append(g)

    panel = px.set_index(["ticker", "date"])
    for g in agg:
        panel = panel.join(g, how="left")
    for c in ("social_sent", "social_n", "news_sent", "news_n"):
        if c not in panel:
            panel[c] = 0.0
    panel = panel.reset_index()
    first_post = posts["ts_utc"].min() if posts is not None and not posts.empty else None
    if first_post is not None:  # keep only the window covered by the social scrape
        panel = panel[panel["date"] >= pd.Timestamp(first_post).tz_convert(None).normalize() - pd.Timedelta(days=1)]
    panel[["social_sent", "social_n", "news_sent", "news_n"]] = panel[["social_sent", "social_n", "news_sent", "news_n"]].fillna(0)
    panel["log_mentions"] = np.log1p(panel["social_n"])
    panel["news_count"] = np.log1p(panel["news_n"])
    panel["is_krx"] = panel["ticker"].map(lambda t: float(exch_of[t] == "KRX"))
    panel["exchange"] = panel["ticker"].map(exch_of)
    panel[["ret_1d", "ret_5d"]] = panel[["ret_1d", "ret_5d"]].fillna(0)
    return panel.sort_values(["date", "ticker"]).reset_index(drop=True)


def _model():
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def _clip(pred, train_target):
    """Tiny samples can produce wild extrapolations; cap at the largest move seen in training."""
    cap = float(np.abs(train_target).max())
    return np.clip(pred, -cap, cap)


def walk_forward(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Expanding-window, one-session-ahead, strictly out-of-sample."""
    known = panel.dropna(subset=["target"])
    dates = sorted(known["date"].unique())
    preds = []
    for i, d in enumerate(dates):
        train = known[known["date"] < d]
        if train["date"].nunique() < MIN_TRAIN_DAYS:
            continue
        test = known[known["date"] == d]
        m = _model().fit(train[FEATURES], train["target"])
        p = test[["ticker", "date", "close", "target"]].copy()
        p["pred_ret"] = _clip(m.predict(test[FEATURES]), train["target"])
        preds.append(p)
    if not preds:
        return pd.DataFrame(), {"note": "not enough sessions for out-of-sample evaluation"}
    oos = pd.concat(preds)
    oos["pred_price"] = oos["close"] * (1 + oos["pred_ret"])
    oos["actual_price"] = oos["close"] * (1 + oos["target"])
    nz = oos[oos["target"] != 0]
    metrics = {
        "oos_predictions": int(len(oos)),
        "oos_sessions": int(oos["date"].nunique()),
        "mae_return_model": float((oos["pred_ret"] - oos["target"]).abs().mean()),
        "mae_return_random_walk": float(oos["target"].abs().mean()),  # baseline: tomorrow = today
        "mape_price_model": float(((oos["pred_price"] - oos["actual_price"]).abs() / oos["actual_price"]).mean()),
        "direction_hit_rate": float((np.sign(nz["pred_ret"]) == np.sign(nz["target"])).mean()) if len(nz) else float("nan"),
        "always_up_hit_rate": float((nz["target"] > 0).mean()) if len(nz) else float("nan"),
    }
    return oos, metrics


def predict_next(panel: pd.DataFrame) -> pd.DataFrame:
    train = panel.dropna(subset=["target"])
    last_date = panel.groupby("ticker")["date"].transform("max")
    latest = panel[panel["date"] == last_date]
    m = _model().fit(train[FEATURES], train["target"])
    out = latest[["exchange", "ticker", "date", "close", "social_n", "social_sent", "news_n", "news_sent"]].copy()
    out["pred_ret"] = _clip(m.predict(latest[FEATURES]), train["target"])
    out["pred_price_n1"] = out["close"] * (1 + out["pred_ret"])
    coefs = dict(zip(FEATURES, m.named_steps["ridge"].coef_.round(5)))
    out.attrs["coefficients"] = coefs
    return out
