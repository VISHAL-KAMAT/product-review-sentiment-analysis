"""Streamlit app: Product Review Sentiment + Aspect Analysis (Amazon Reviews 2023)."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import absa_utils as U

st.set_page_config(page_title="Review Sentiment + Aspects", page_icon="🛒", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))


def path(name):
    return os.path.join(HERE, name)


# ----------------------------------------------------------------------------
# Load the trained model. If the saved file does not match the server's
# scikit-learn version, retrain quickly from the small bundled sample.
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model ...")
def load_model():
    try:
        return joblib.load(path("sentiment_model.joblib")), "loaded saved model"
    except Exception:
        sample = pd.read_csv(path("app_sample.csv.gz"))
        params = {}
        if os.path.exists(path("best_params.json")):
            params = json.load(open(path("best_params.json")))
        pipe = U.make_pipeline(C=params.get("C", 2.0), ngram=tuple(params.get("ngram", (1, 2))))
        pipe.fit(sample["text"].astype(str), sample["label"].astype(int))
        return pipe, "retrained at start-up from the bundled sample (saved file was not compatible)"


@st.cache_data
def load_csv(name):
    p = path(name)
    return pd.read_csv(p) if os.path.exists(p) else None


pipe, model_note = load_model()
PARAMS = json.load(open(path("best_params.json"))) if os.path.exists(path("best_params.json")) else {}
SCORER_KIND = PARAMS.get("scorer", "model")
EXAMPLES = {
    "Mixed review": "The camera is amazing and the screen is bright, but the battery barely lasts half a day. Shipping was fast though.",
    "Negative review": "Stopped working after two weeks. The charger gets very hot and customer service never replied to my refund request.",
    "Positive review": "Perfect fit, feels sturdy and looks great. Great price for the quality, arrived early and easy to install.",
}


def sent_icon(s):
    return f"{U.EMOJI.get(s, '')} {s}"


st.title("🛒 Product Review Sentiment + Aspect Analysis")
st.caption("Trained on Amazon Reviews 2023 (McAuley Lab), Cell Phones and Accessories, reviews from 2019 onward. "
           "Decision-support demo, not a verdict on any product.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Analyze a review", "Batch (CSV)", "Aspect insights", "Model results", "About and limits"])

# ----------------------------------------------------------------------------
with tab1:
    st.subheader("Paste a product review")
    choice = st.selectbox("Or pick an example", ["(write my own)"] + list(EXAMPLES))
    default = EXAMPLES.get(choice, "")
    text = st.text_area("Review text", value=default, height=150)
    thr = st.slider("Aspect sentiment threshold", 0.05, 0.5, 0.20, 0.05,
                    help="A clause counts as positive/negative only if its score is beyond this value.")
    if st.button("Analyze", type="primary") and text.strip():
        res = U.analyze_review(text, pipe, thr, SCORER_KIND)
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Overall sentiment", sent_icon(res["label"]))
            st.caption("Predicted from the whole review (3 classes).")
        with c2:
            probs = pd.Series(res["probs"]).reindex(U.LABELS)
            st.bar_chart(probs)
        st.markdown("#### Aspects found")
        a = res["aspects"]
        if a.empty:
            st.info("No known aspect was mentioned. The overall sentiment above still applies.")
        else:
            show = a.assign(sentiment=a["sent"].map(sent_icon), score=a["score"].round(2))
            st.dataframe(show[["aspect", "sentiment", "score", "clause"]], hide_index=True)
            agg = a.groupby("aspect")["score"].mean().sort_values()
            st.bar_chart(agg)
        st.caption("Each sentence is split at words like 'but' and 'however', so one review can be "
                   "positive about the camera and negative about the battery.")

# ----------------------------------------------------------------------------
with tab2:
    st.subheader("Upload many reviews")
    st.write("CSV with a column named **text** (optional: **title**, **rating**). The first 2,000 rows are used.")
    up = st.file_uploader("CSV file", type=["csv"])
    if up is not None:
        df = pd.read_csv(up).head(2000)
        if "text" not in df.columns:
            st.error("The file needs a column called 'text'.")
        else:
            title = df["title"].fillna("") if "title" in df.columns else pd.Series([""] * len(df))
            clean = [U.build_text(a, b) for a, b in zip(title, df["text"].fillna(""))]
            pred = pipe.predict(clean)
            df["predicted_sentiment"] = [U.LABELS[int(p)] for p in pred]
            st.dataframe(df.head(50))
            exp = U.explode_aspects(clean, list(range(len(clean))))
            sc = U.score_clauses(exp, U.get_scorer(pipe, SCORER_KIND))
            if len(sc):
                st.markdown("#### Aspect summary for this file")
                st.dataframe(U.aspect_summary(sc))
            st.download_button("Download predictions", df.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")

# ----------------------------------------------------------------------------
with tab3:
    st.subheader("What do customers talk about, and how do they feel?")
    summ = load_csv("aspect_summary.csv")
    trend = load_csv("aspect_trend.csv")
    if summ is None:
        st.warning("aspect_summary.csv not found. Run the notebook first.")
    else:
        summ = summ.set_index("aspect")
        st.markdown("**Aspect table** (computed on reviews from the held-out test period)")
        st.dataframe(summ)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("Net sentiment (% positive minus % negative)")
            st.bar_chart(summ["net_sentiment"].sort_values())
        with c2:
            st.markdown("Pain index (talked about a lot AND often negative)")
            st.bar_chart(summ["pain_index"].sort_values())
    if trend is not None:
        st.markdown("#### Share of negative mentions over time")
        st.caption("All periods. Earlier quarters overlap the model's training period, so use this chart to see direction, not accuracy.")
        pivot = trend.pivot(index="quarter", columns="aspect", values="pct_neg")
        pick = st.multiselect("Aspects", list(pivot.columns), default=list(pivot.columns)[:4])
        if pick:
            st.line_chart(pivot[pick])

# ----------------------------------------------------------------------------
with tab4:
    st.subheader("Model comparison on unseen, later reviews")
    res = load_csv("results.csv")
    if res is not None:
        st.dataframe(res, hide_index=True)
    st.caption("Split by time: train on earlier reviews, test on later ones. Macro-F1 is the main metric "
               "because most reviews are positive.")
    for fig in ["fig_confusion.png", "fig_leakage.png", "fig_top_words.png", "fig_aspect_trend.png"]:
        if os.path.exists(path(fig)):
            st.image(path(fig))

# ----------------------------------------------------------------------------
with tab5:
    st.subheader("About and limits")
    st.markdown(
        """
- **Labels come from star ratings** (1-2 negative, 3 neutral, 4-5 positive). Stars are a noisy proxy for what the text says.
- **Aspects are found with a keyword lexicon**, so unusual wording is missed and some words are ambiguous.
- **Aspect sentiment is scored per clause** with the method chosen in the notebook (trained model, VADER lexicon, or the average of both), and checked against a manual sample.
- **Neutral (3-star) reviews are the hardest class** and the least reliable.
- **Sarcasm, mixed feelings and negation** can still fool the model.
- **Category-specific:** trained on phone accessories. Other product types may behave differently.
- **Reviews can be fake or incentivised**; no fake-review filter is applied.
- Data end in September 2023, and the app is a decision-support demo, not a product verdict.
        """
    )
    st.caption(f"Model status: {model_note}")
