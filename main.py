"""Run the full pipeline:  python -m src.main"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv

from . import config, ingest_news, ingest_social, model, prices, report
from .sentiment import score

OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")


def label(s: float) -> str:
    return "bullish" if s > 0.05 else "bearish" if s < -0.05 else "neutral"


def position(pred_ret: float, sent: float) -> str:
    """Only take a position when model and crowd agree; otherwise stay flat."""
    if pred_ret > 0.003 and sent >= 0:
        return "LONG"
    if pred_ret < -0.003 and sent <= 0:
        return "SHORT"
    return "FLAT"


def main():
    load_dotenv()
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")

    print("1/5 social posts ...")
    posts, meta = ingest_social.collect()
    meta["lookback_days"] = config.LOOKBACK_DAYS
    print(f"    {len(posts)} posts, mode={meta['mode']}, notes={meta['errors']}")

    print("2/5 news (exa) ...")
    news, nmeta = ingest_news.collect()
    meta["news"] = nmeta
    print(f"    {len(news)} news items ({nmeta.get('exa')})")

    print("3/5 prices ...")
    tickers = [t["ticker"] for ts in config.UNIVERSE.values() for t in ts]
    px = prices.daily(tickers)

    print("4/5 features + walk-forward model ...")
    panel = model.build_panel(posts, news, px, config.UNIVERSE)
    oos, metrics = model.walk_forward(panel)
    nxt = model.predict_next(panel)
    metrics["coefficients(std)"] = json.dumps(nxt.attrs["coefficients"])

    # per-ticker summary over the whole 10-day window
    if not posts.empty:
        posts["sent"] = posts["text"].map(score)
    rows = []
    for exch, ts in config.UNIVERSE.items():
        for t in ts:
            p = posts[posts.ticker == t["ticker"]] if not posts.empty else pd.DataFrame()
            n = news[news.ticker == t["ticker"]] if not news.empty else pd.DataFrame()
            lv = prices.levels(px[px.ticker == t["ticker"]].sort_values("date"))
            pr = nxt[nxt.ticker == t["ticker"]].iloc[0]
            sent = float(p["sent"].mean()) if len(p) else 0.0
            nsent = float(n["text"].map(score).mean()) if len(n) else 0.0
            rows.append(dict(exchange=exch, ticker=t["ticker"], name=t["name"], price=float(pr.close),
                             mentions=int(len(p)), sentiment=sent, news_items=int(len(n)), news_sentiment=nsent,
                             direction=label(0.7 * sent + 0.3 * nsent), pred_ret=float(pr.pred_ret),
                             pred_price_n1=float(pr.pred_price_n1), position=position(pr.pred_ret, sent),
                             as_of=str(pr.date.date()), **{k: float(v) for k, v in lv.items()}))
    table = pd.DataFrame(rows)

    print("5/5 outputs ...")
    posts.to_csv(os.path.join(OUT, "raw", f"posts_{stamp}.csv"), index=False)
    if not news.empty:
        news.to_csv(os.path.join(OUT, "raw", f"news_{stamp}.csv"), index=False)
    table.to_csv(os.path.join(OUT, "tickers_summary.csv"), index=False)
    table.to_json(os.path.join(OUT, "tickers_summary.json"), orient="records", indent=2)
    log = os.path.join(OUT, "predictions_log.csv")
    table.assign(run_utc=stamp)[["run_utc", "exchange", "ticker", "as_of", "price", "pred_price_n1", "pred_ret", "position"]] \
        .to_csv(log, mode="a", header=not os.path.exists(log), index=False)
    with open(os.path.join(OUT, "run_meta.json"), "w") as f:
        json.dump({"meta": meta, "metrics": metrics}, f, indent=2, default=str)
    report.build(table, oos, metrics, meta, posts, os.path.join(OUT, "report.html"))

    print("\nMetrics:", json.dumps(metrics, indent=2))
    print(table[["exchange", "ticker", "mentions", "sentiment", "direction", "price", "pred_price_n1", "position"]]
          .to_string(index=False))
    print(f"\nReport: {os.path.join(OUT, 'report.html')}")


if __name__ == "__main__":
    main()
