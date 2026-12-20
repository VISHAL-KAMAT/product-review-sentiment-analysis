"""Shared helpers for Product Review Sentiment + Aspect Analysis.

The SAME code is used in the notebook (training) and in the Streamlit app
(deployment), so the app can never drift away from what was evaluated.
"""
import html
import re

import numpy as np
import pandas as pd

LABELS = ["negative", "neutral", "positive"]          # class ids 0, 1, 2
EMOJI = {"negative": "🔴", "neutral": "🟡", "positive": "🟢"}


# ----------------------------------------------------------------------------
# 1. Labels and text cleaning
# ----------------------------------------------------------------------------
def rating_to_label(r):
    """1-2 stars -> 0 (negative), 3 stars -> 1 (neutral), 4-5 stars -> 2 (positive)."""
    r = float(r)
    return 0 if r <= 2.5 else (1 if r < 3.5 else 2)


_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_NUMW = r"(?:[1-5]|one|two|three|four|five)"
# Phrases that give the star rating away ("5 stars", "4/5", "one star", "3 out of 5").
_STAR = re.compile(
    rf"\b{_NUMW}[\s-]*stars?\b|\b[1-5]\s*/\s*5\b|\b{_NUMW}\s+out\s+of\s+(?:5|five)\b",
    re.I,
)


def has_star_mention(t):
    return bool(_STAR.search(str(t)))


def clean_text(t, mask_stars=True, max_words=250):
    """Remove HTML, URLs and (optionally) star-rating phrases; cap very long reviews."""
    t = html.unescape(str(t))
    t = _TAG.sub(" ", t)
    t = _URL.sub(" ", t)
    if mask_stars:
        t = _STAR.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    words = t.split(" ")
    if len(words) > max_words:
        t = " ".join(words[:max_words])
    return t


def build_text(title, text, **kw):
    """Title + body, because both are visible to a model at prediction time."""
    title = clean_text(title, **kw)
    body = clean_text(text, **kw)
    if title and body:
        sep = "" if title[-1] in ".!?" else "."
        return f"{title}{sep} {body}"
    return title or body


# ----------------------------------------------------------------------------
# 2. Aspect lexicon (rule-based, transparent, easy to explain in a viva)
# ----------------------------------------------------------------------------
ASPECT_PATTERNS = {
    "Battery & Charging": r"batter\w*|charg\w*|power ?bank|mah|drain\w*|plug(?:ged)? in|wall adapter",
    "Screen & Display": r"screen\w*|display\w*|resolution|brightness|glare|pixel\w*|bubbles?|tempered glass|oled|lcd",
    "Camera & Photos": r"camera\w*|photo\w*|picture\w*|lens\w*|selfie\w*|zoom|video\w*|footage|autofocus|flash",
    "Sound & Calls": r"sound\w*|audio|volume|bass|treble|speakers?|mic|microphone|noise[- ]cancel\w*|call quality|static",
    "Price & Value": r"price\w*|cost\w*|cheap\w*|expensive|overpriced|worth|value|money|bargain|deal|afford\w*|pricey|bucks?",
    "Build & Durability": r"quality|durab\w*|sturdy|flimsy|broke\w*|crack\w*|material\w*|plastic|built|build|scratch\w*|fell apart|falls apart|lasted?|lasting|worn|rubber|silicone|rust\w*|snapped|stopped working|defective",
    "Fit & Compatibility": r"fit\w*|compatib\w*|snug|loose|tight|size\w*|works? with|cutouts?|ports?",
    "Performance & Speed": r"fast\w*|slow\w*|speed\w*|lag\w*|performance|perform\w*|responsive\w*|smooth\w*|freez\w*|glitch\w*|crash\w*|signal|connect\w*|bluetooth|wi-?fi|pairing|reliab\w*",
    "Delivery & Packaging": r"ship\w*|deliver\w*|arriv\w*|packag\w*|box|packed|wrapped|seller|late|on time|came damaged|sealed",
    "Customer Service & Returns": r"customer service|customer support|tech support|refund\w*|return\w*|warrant\w*|replace\w*|contact\w*|exchange|responded|rma",
    "Design & Ease of Use": r"design\w*|look\w*|colou?r\w*|style|stylish|sleek|easy|setup|set up|install\w*|instructions?|comfortabl\w*|lightweight|heavy|bulky|buttons?|grip\w*|feel\w*",
}
ASPECT_RE = {a: re.compile(rf"\b(?:{p})\b", re.I) for a, p in ASPECT_PATTERNS.items()}
ASPECT_NAMES = list(ASPECT_PATTERNS)

_SENT = re.compile(r"(?<=[.!?])\s+|\n+|;\s+")
_CONTRAST = re.compile(r"\b(?:but|however|although|though|except|yet|whereas)\b", re.I)


def split_clauses(text, min_words=3):
    """Split a review into sentences, then at contrast words (but, however ...).

    'The camera is great but the battery is poor' -> two clauses, so each
    aspect gets its own sentiment instead of one mixed score.
    """
    out = []
    for s in _SENT.split(str(text)):
        for c in _CONTRAST.split(s):
            c = c.strip(" ,.-!?:")
            if len(c.split()) >= min_words:
                out.append(c)
    return out


def detect_aspects(clause):
    return [a for a, rx in ASPECT_RE.items() if rx.search(clause)]


def explode_aspects(texts, ids):
    """One row per (review, clause, aspect)."""
    rows = []
    for rid, t in zip(ids, texts):
        for c in split_clauses(t):
            for a in detect_aspects(c):
                rows.append((rid, a, c))
    return pd.DataFrame(rows, columns=["review_id", "aspect", "clause"])


# ----------------------------------------------------------------------------
# 3. Sentiment scorers for clauses (score in [-1, +1])
# ----------------------------------------------------------------------------
def model_scorer(pipe):
    """P(positive) - P(negative) from the trained review-level classifier."""
    classes = list(pipe.classes_)
    ip, ineg = classes.index(2), classes.index(0)

    def f(clauses):
        p = pipe.predict_proba(list(clauses))
        return p[:, ip] - p[:, ineg]
    return f


def vader_scorer():
    """Lexicon-based cross-check (needs: pip install vaderSentiment)."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    an = SentimentIntensityAnalyzer()
    return lambda cl: np.array([an.polarity_scores(c)["compound"] for c in cl])


def hybrid_scorer(pipe):
    """Average of the trained model and VADER (lexicon): robust on short clauses."""
    m, v = model_scorer(pipe), vader_scorer()
    return lambda cl: (np.asarray(m(cl), dtype=float) + np.asarray(v(cl), dtype=float)) / 2


def get_scorer(pipe, kind="model"):
    """kind = 'model' | 'vader' | 'hybrid'. Falls back to 'model' if vaderSentiment is missing."""
    try:
        if kind == "vader":
            return vader_scorer()
        if kind == "hybrid":
            return hybrid_scorer(pipe)
    except Exception:
        pass
    return model_scorer(pipe)


def score_to_label(s, thr=0.2):
    s = np.asarray(s, dtype=float)
    return np.where(s > thr, "positive", np.where(s < -thr, "negative", "neutral"))


def score_clauses(exp_df, scorer, thr=0.2, chunk=50000):
    """Score each unique clause once, then map back to the (review, aspect) rows."""
    if exp_df.empty:
        return exp_df.assign(score=[], sent=[])
    uniq = exp_df["clause"].unique()
    scores = []
    for i in range(0, len(uniq), chunk):
        scores.append(np.asarray(scorer(list(uniq[i:i + chunk])), dtype=float))
    mapping = dict(zip(uniq, np.concatenate(scores)))
    out = exp_df.copy()
    out["score"] = out["clause"].map(mapping)
    out["sent"] = score_to_label(out["score"], thr)
    return out


def aspect_summary(scored):
    """Mentions, sentiment mix and a simple 'pain index' per aspect."""
    g = scored.groupby("aspect")
    s = pd.DataFrame({
        "mentions": g.size(),
        "reviews": g["review_id"].nunique(),
        "mean_score": g["score"].mean(),
        "pct_pos": g["sent"].apply(lambda x: (x == "positive").mean() * 100),
        "pct_neg": g["sent"].apply(lambda x: (x == "negative").mean() * 100),
    })
    s["net_sentiment"] = s["pct_pos"] - s["pct_neg"]
    s["mention_share"] = s["mentions"] / s["mentions"].sum() * 100
    # high when an aspect is both talked about a lot AND often negative
    s["pain_index"] = s["mention_share"] * s["pct_neg"] / 100
    return s.sort_values("pain_index", ascending=False).round(2)


# ----------------------------------------------------------------------------
# 4. Training pipeline + one-call analysis (used by the app)
# ----------------------------------------------------------------------------
def make_pipeline(C=2.0, ngram=(1, 2), min_df=3, max_features=200000):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=tuple(ngram), min_df=min_df,
                                  max_features=max_features, sublinear_tf=True,
                                  strip_accents="unicode")),
        ("clf", LogisticRegression(C=C, max_iter=1000, class_weight="balanced")),
    ])


def analyze_review(text, pipe, thr=0.2, scorer_kind="model"):
    """Overall sentiment + aspect-level sentiment for ONE piece of text."""
    clean = clean_text(text)
    probs = pipe.predict_proba([clean])[0]
    classes = list(pipe.classes_)
    prob_by_label = {LABELS[c]: float(p) for c, p in zip(classes, probs)}
    label = max(prob_by_label, key=prob_by_label.get)
    exp = explode_aspects([clean], [0])
    scored = score_clauses(exp, get_scorer(pipe, scorer_kind), thr)
    return {"label": label, "probs": prob_by_label, "aspects": scored, "clean": clean}
