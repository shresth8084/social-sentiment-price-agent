# Social-sentiment n+1 price prediction (HKEX + KRX)

Python pipeline that scrapes retail-investor posts for **5 assets on each of two exchanges**
(Hong Kong HKEX and Korea KRX), adds recent news from **exa.com**, scores sentiment, aligns
everything with daily price bars, and predicts each asset's **next-session (n+1) close** with
walk-forward out-of-sample validation. Output is a visual HTML report.

## Universe

| HKEX | KRX |
|---|---|
| 0700.HK Tencent | 005930.KS Samsung Electronics |
| 9988.HK Alibaba | 000660.KS SK Hynix |
| 0005.HK HSBC | 035420.KS NAVER |
| 1299.HK AIA | 005380.KS Hyundai Motor |
| 3690.HK Meituan | 035720.KS Kakao |

## Sources (2+ social sources per exchange)

| Exchange | Source | How |
|---|---|---|
| KRX | **Naver Finance discussion board (종목토론실)** | Apify `apify/cheerio-scraper` on Naver's board JSON endpoint |
| KRX | **Telegram** public channels | Apify `apify/cheerio-scraper` on `t.me/s/<channel>` previews, ticker/keyword matching |
| HKEX | **Futu / Moomoo community** | Apify `apify/web-scraper` (page is JS-rendered) |
| HKEX | **Telegram** public channels | as above |
| HKEX | Naver foreign-stock boards | Korean retail investors on HK names (low volume, extra signal) |
| both | **exa.com news** | `exa_py.search_and_contents`, last 10 days, category `news` |

Per post the pipeline keeps: UTC timestamp, text, likes/reactions, reposts/comments, views and
author/channel follower counts. Without an `APIFY_TOKEN` the same pages are fetched directly with
`requests` (useful for local testing; Futu is skipped in that mode because it needs a browser).

## What is produced per ticker

`output/tickers_summary.csv|json` and `output/report.html`:

* ticker, asset name, current price
* social mentions, engagement-weighted sentiment, news count and news sentiment
* direction (bullish / bearish / neutral)
* position (LONG / SHORT / FLAT: a position is taken only when the model and the crowd agree)
* support / resistance: floor pivots (S1, S2, R1, R2) and 20-day swing low / high
* predicted n+1 close and expected move
* report: tickers ranked by social mentions / sentiment per exchange, prediction chart,
  walk-forward scatter, sample posts

## Method

1. **Time alignment.** Each post/news item is mapped, in exchange local time, to the session whose
   close it precedes (HKEX 16:00 HKT, KRX 15:30 KST); anything after the close rolls to the next
   session. Session *d* features use only information up to close(*d*); the target is
   close(*d*+1)/close(*d*) − 1. No look-ahead.
2. **Sentiment.** Multilingual lexicon (English / Traditional + Simplified Chinese / Korean,
   including retail slang such as 떡상, 떡락 and 손절), weighted by log-damped engagement, so one
   viral post cannot dominate.
3. **Features.** log(mentions), social sentiment, news sentiment, log(news count), 1-day and 5-day
   returns, and an exchange flag. The panel is pooled across all 10 tickers.
4. **Model.** Standardised Ridge regression (strong regularisation for a small sample). Predictions
   are capped at the largest move seen in training.
5. **Validation.** Expanding-window walk-forward: for every session the model is trained only on
   earlier sessions and predicts the next one. It is compared against a **random-walk baseline**
   (tomorrow = today) and an "always up" direction baseline.
6. **Checking results.** Every run appends its n+1 predictions to `output/predictions_log.csv`.
   `python evaluate.py` downloads the realised closes and reports MAPE and direction hit-rate.

## Files

`config.py` (universe, sources), `ingest_social.py` (Apify / direct scraping), `ingest_news.py` (Exa),
`prices.py` (prices, support/resistance), `sentiment.py`, `model.py` (alignment, walk-forward, n+1),
`report.py`, `main.py` (pipeline), `evaluate.py` (score past predictions).
`report.html`, `tickers_summary.csv|json`, `predictions_log.csv` and `run_meta.json` are the
outputs of a sample run (direct-HTTP mode, no Apify/Exa keys).

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add APIFY_TOKEN and EXA_API_KEY
python main.py              # writes output/report.html
python evaluate.py          # after the next session: score the logged predictions
```

## Honest limitations

* Ten days of social data gives only a handful of sessions per ticker, so the out-of-sample
  statistics are noisy. The report shows the baseline next to the model for this reason.
* Hong Kong retail chatter is mostly on LIHKG and in the Futu app, both of which block simple
  scraping. That makes HKEX coverage depend on the Apify browser actor. Korean coverage
  (Naver) is dense.
* A lexicon is a deliberate speed and portability trade-off. A multilingual transformer
  (e.g. XLM-R sentiment) is a drop-in replacement for `sentiment.score`.
* Telegram channels are configurable in `config.py`. Public channels that discuss these
  specific tickers daily are scarce.
