"""Score logged n+1 predictions against what actually happened:  python -m src.evaluate"""
import os

import pandas as pd

from . import prices

LOG = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output", "predictions_log.csv")


def main():
    log = pd.read_csv(LOG, parse_dates=["as_of"])
    px = prices.daily(sorted(log.ticker.unique()), period="3mo")
    px["date"] = pd.to_datetime(px["date"]).dt.tz_localize(None).dt.normalize()
    out = []
    for _, r in log.iterrows():
        nxt = px[(px.ticker == r.ticker) & (px.date > r.as_of)].sort_values("date").head(1)
        if nxt.empty:
            continue
        actual = float(nxt.close.iloc[0])
        out.append({**r.to_dict(), "actual_n1": actual, "abs_err_pct": abs(r.pred_price_n1 - actual) / actual * 100,
                    "direction_ok": (r.pred_price_n1 - r.price) * (actual - r.price) > 0})
    if not out:
        print("No prediction has a realised n+1 close yet - run again after the next session.")
        return
    df = pd.DataFrame(out)
    print(df[["ticker", "as_of", "price", "pred_price_n1", "actual_n1", "abs_err_pct", "direction_ok"]].to_string(index=False))
    print(f"\nMAPE {df.abs_err_pct.mean():.2f}%  |  direction hit-rate {df.direction_ok.mean():.0%}  (n={len(df)})")


if __name__ == "__main__":
    main()
