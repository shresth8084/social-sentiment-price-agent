"""Lightweight multilingual (EN / 繁中 / 简中 / 한국어) lexicon sentiment.

Chosen over a transformer so the pipeline runs on a laptop with no GPU/model download.
Score in [-1, 1] = (pos - neg) / (pos + neg), 0 when no sentiment words are found.
"""
import math
import re

POS = {
    # English
    "buy", "bull", "bullish", "upgrade", "beat", "beats", "surge", "surges", "rally", "rallies", "gain", "gains",
    "record", "strong", "outperform", "growth", "rebound", "up", "higher", "profit", "boost", "soar", "soars",
    "jump", "jumps", "positive", "optimistic", "undervalued", "breakout", "moon",
    # Chinese
    "升", "漲", "涨", "買", "买", "利好", "看好", "反彈", "反弹", "突破", "新高", "強勁", "强劲", "增長", "增长", "盈利", "上調", "上调", "牛",
    # Korean
    "상승", "매수", "호재", "급등", "떡상", "가즈아", "반등", "저평가", "신고가", "돌파", "실적개선", "흑자", "강세", "기대", "오른다", "오름",
}
NEG = {
    "sell", "bear", "bearish", "downgrade", "miss", "misses", "plunge", "plunges", "drop", "drops", "fall", "falls",
    "weak", "underperform", "loss", "losses", "down", "lower", "crash", "slump", "fear", "risk", "probe", "fine",
    "lawsuit", "negative", "overvalued", "cut", "cuts", "selloff",
    "跌", "沽", "賣", "卖", "利淡", "看淡", "暴跌", "下調", "下调", "虧損", "亏损", "熊", "新低", "疲弱", "風險", "风险",
    "하락", "매도", "악재", "급락", "떡락", "손절", "폭락", "고점", "물림", "적자", "약세", "공매도", "끝났", "내린다",
}
_word = re.compile(r"[a-z]+")


def score(text: str) -> float:
    if not text:
        return 0.0
    low = text.lower()
    words = _word.findall(low)
    pos = sum(w in POS for w in words)
    neg = sum(w in NEG for w in words)
    # CJK terms are substrings (no spaces between words)
    pos += sum(low.count(t) for t in POS if not t.isascii())
    neg += sum(low.count(t) for t in NEG if not t.isascii())
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


def engagement_weight(likes, reposts, views, followers) -> float:
    """Posts that more people saw/reacted to count more; log-damped so one viral post can't dominate."""
    return 1.0 + math.log1p(likes + 2 * reposts) + 0.25 * math.log1p(views) + 0.1 * math.log1p(followers)
