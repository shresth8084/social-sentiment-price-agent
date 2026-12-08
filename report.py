"""Visual HTML report: tickers ranked by social mentions / sentiment, per exchange."""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

GREEN, RED, GREY = "#1a9850", "#d73027", "#9e9e9e"


def _img(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"/>'


def _bar(df: pd.DataFrame, title: str) -> str:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    d = df.sort_values("mentions")
    ax[0].barh(d["label"], d["mentions"], color=[GREEN if s > 0.05 else RED if s < -0.05 else GREY for s in d["sentiment"]])
    ax[0].set_title("Social mentions (colour = sentiment)")
    d = df.sort_values("pred_ret")
    ax[1].barh(d["label"], d["pred_ret"] * 100, color=[GREEN if x > 0 else RED for x in d["pred_ret"]])
    ax[1].axvline(0, color="k", lw=0.6)
    ax[1].set_title("Predicted n+1 move (%)")
    fig.suptitle(title, fontweight="bold")
    return _img(fig)


def _oos_chart(oos: pd.DataFrame) -> str:
    if oos.empty:
        return "<p>Not enough sessions for an out-of-sample chart.</p>"
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter(oos["target"] * 100, oos["pred_ret"] * 100, s=18, alpha=0.7)
    lim = max(abs(oos["target"]).max(), abs(oos["pred_ret"]).max()) * 110
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.6)
    ax.axhline(0, color="grey", lw=0.4); ax.axvline(0, color="grey", lw=0.4)
    ax.set_xlabel("actual next-day return (%)"); ax.set_ylabel("predicted (%)")
    ax.set_title("Walk-forward out-of-sample predictions")
    return _img(fig)


def build(table: pd.DataFrame, oos: pd.DataFrame, metrics: dict, meta: dict, posts: pd.DataFrame, path: str):
    parts = [f"""<html><head><meta charset="utf-8"><title>Social sentiment price prediction</title>
<style>body{{font-family:-apple-system,Segoe UI,sans-serif;max-width:1150px;margin:24px auto;color:#222}}
table{{border-collapse:collapse;font-size:13px;margin:8px 0 18px}}td,th{{border:1px solid #ddd;padding:4px 7px;text-align:right}}
th{{background:#f3f3f3}}td:first-child,td:nth-child(2){{text-align:left}}.pos{{color:{GREEN}}}.neg{{color:{RED}}}
.note{{background:#fff8e1;padding:8px 12px;border-left:4px solid #f9a825;font-size:13px}}</style></head><body>
<h1>Social sentiment → n+1 price prediction</h1>
<p>Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} · ingestion mode: <b>{meta.get('mode')}</b> ·
{len(posts)} social posts matched in the last {meta.get('lookback_days')} days</p>"""]

    for exch, g in table.groupby("exchange"):
        g = g.sort_values(["mentions", "sentiment"], ascending=False)
        parts.append(f"<h2>{exch}</h2>")
        parts.append(_bar(g.assign(label=g["name"]), f"{exch}: ranked by social mentions"))
        cols = ["ticker", "name", "price", "mentions", "sentiment", "news_items", "news_sentiment", "direction",
                "pred_price_n1", "pred_ret", "position", "s1", "s2", "r1", "r2", "swing_low_20d", "swing_high_20d"]
        rows = []
        for _, r in g[cols].iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if c in ("sentiment", "news_sentiment"):
                    cls = "pos" if v > 0.05 else "neg" if v < -0.05 else ""
                    cells.append(f'<td class="{cls}">{v:+.2f}</td>')
                elif c == "pred_ret":
                    cells.append(f'<td class="{"pos" if v > 0 else "neg"}">{v*100:+.2f}%</td>')
                elif isinstance(v, float):
                    cells.append(f"<td>{v:,.2f}</td>")
                else:
                    cells.append(f"<td>{html.escape(str(v))}</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")
        parts.append("<table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>" + "".join(rows) + "</table>")

    parts.append("<h2>Validation (walk-forward, strictly out-of-sample)</h2>")
    parts.append("<table>" + "".join(f"<tr><td>{k}</td><td>{v:.4f}</td></tr>" if isinstance(v, float)
                                     else f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in metrics.items()) + "</table>")
    parts.append(_oos_chart(oos))
    parts.append("""<p class="note">Read with care: the social window is only ~10 days, so the model sees a
    few dozen ticker-days. The random-walk baseline (tomorrow = today) is the bar to beat; the hit-rate is
    compared with an "always up" baseline. Predictions are logged to <code>output/predictions_log.csv</code>
    and scored later with <code>python -m src.evaluate</code>.</p>""")

    if not posts.empty:
        parts.append("<h2>Sample posts</h2><table><tr><th>ticker</th><th>source</th><th>time (UTC)</th><th>sent</th><th>text</th></tr>")
        for _, r in posts.sort_values("ts_utc", ascending=False).groupby("ticker").head(2).iterrows():
            parts.append(f"<tr><td>{r.ticker}</td><td>{r.source}</td><td>{r.ts_utc:%m-%d %H:%M}</td>"
                         f"<td>{r.sent:+.2f}</td><td style='text-align:left'>{html.escape(str(r.text)[:160])}</td></tr>")
        parts.append("</table>")
    if meta.get("errors"):
        parts.append("<h3>Ingestion notes</h3><ul>" + "".join(f"<li>{html.escape(e)}</li>" for e in meta["errors"]) + "</ul>")
    parts.append("</body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
