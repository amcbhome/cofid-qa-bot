from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

st.set_page_config(
    page_title="CoFID Nutrition Q&A Bot",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="collapsed",
)

DATA_PATH = Path(__file__).parent / "data" / "cofid_foods.parquet"

NUTRIENT_COLS = {
    "calorie": "Energy (kcal) (kcal)",
    "calories": "Energy (kcal) (kcal)",
    "kcal": "Energy (kcal) (kcal)",
    "energy": "Energy (kcal) (kcal)",
    "protein": "Protein (g)",
    "fat": "Fat (g)",
    "carb": "Carbohydrate (g)",
    "carbs": "Carbohydrate (g)",
    "carbohydrate": "Carbohydrate (g)",
    "fibre": "AOAC fibre (g)",
    "fiber": "AOAC fibre (g)",
    "iron": "Iron (mg)",
    "calcium": "Calcium (mg)",
    "sodium": "Sodium (mg)",
    "salt": "Sodium (mg)",
    "vitamin d": "Vitamin D (µg)",
    "vitamin c": "Vitamin C (mg)",
    "folate": "Folate (µg)",
}

COMPOSITE_RE = re.compile(
    r"\b(sandwich|curry|pie|pizza|takeaway|battered|roast|casserole|stew|fu yung|salad)\b",
    re.I,
)


@st.cache_data
def load_data(path: Path):
    df = pd.read_parquet(path).drop_duplicates(subset=["Food Code"]).reset_index(drop=True)
    names = df["Food Name"].fillna("")
    desc = df["Description"].fillna("") if "Description" in df.columns else pd.Series("", index=df.index)

    # Data-driven simplicity prior: shorter names & non-composite dishes tie-break cleanly
    comma_penalty = names.str.count(",") * 0.015
    composite_penalty = names.str.contains(COMPOSITE_RE).astype(float) * 0.06
    simplicity = -(comma_penalty + composite_penalty)

    corpus = (names + " " + desc).tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    matrix = vec.fit_transform(corpus)
    return df, vec, matrix, simplicity.to_numpy()


def _fmt(val, unit: str):
    if pd.isna(val):
        return None
    return f"{float(val):.1f} {unit}"


def _format_row(row: pd.Series, requested_cols: list[str]) -> str:
    name = row["Food Name"]
    if requested_cols:
        parts = []
        for col in requested_cols:
            if col in row.index and pd.notna(row[col]):
                label = col.split(" (")[0].lower()
                parts.append(f"{label} **{float(row[col]):.1f}**")
        body = ", ".join(parts) if parts else "no recorded value for that nutrient"
        return f"**{name}** (per 100g): {body}."

    bits = [
        f"**{v}**" if (v := _fmt(row.get("Energy (kcal) (kcal)"), "kcal")) else None,
        f"{v} protein" if (v := _fmt(row.get("Protein (g)"), "g")) else None,
        f"{v} fat" if (v := _fmt(row.get("Fat (g)"), "g")) else None,
        f"{v} carbs" if (v := _fmt(row.get("Carbohydrate (g)"), "g")) else None,
        f"{v} fibre" if (v := _fmt(row.get("AOAC fibre (g)"), "g")) else None,
    ]
    return f"**{name}** (per 100g): {', '.join(b for b in bits if b)}."


def retrieve_candidates(query: str, df, vec, matrix, simplicity, top_k: int = 4):
    qv = vec.transform([query])
    sims = cosine_similarity(qv, matrix).ravel()
    scores = sims + simplicity
    idx = np.argsort(-scores)[:top_k]
    out = df.iloc[idx].copy()
    out["_score"] = scores[idx]
    out["_sim"] = sims[idx]
    return out


def main() -> None:
    st.title("📊 CoFID Nutrition Q&A Bot")
    st.caption("McCance & Widdowson (2021) — TF-IDF retrieval with disambiguation")

    if not DATA_PATH.exists():
        st.error("Missing `data/cofid_foods.parquet`.")
        st.stop()

    df, vec, matrix, simplicity = load_data(DATA_PATH)

    st.session_state.setdefault("messages", [
        {"role": "assistant", "content": "Ask about a food (e.g. *boiled egg*, *porridge*, *cheddar*)."}
    ])
    st.session_state.setdefault("pending_candidates", None)
    st.session_state.setdefault("pending_nutrients", [])

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Disambiguation buttons when the top match isn't clear
    if st.session_state.pending_candidates is not None:
        st.caption("Closest CoFID matches — tap one to lock it in:")
        for cand in st.session_state.pending_candidates:
            label = f"{cand['Food Name']} ({cand['Food Code']})"
            if st.button(label, key=f"pick_{cand['Food Code']}", use_container_width=True):
                row = df[df["Food Code"] == cand["Food Code"]].iloc[0]
                reply = _format_row(row, st.session_state.pending_nutrients)
                st.session_state.messages.append({"role": "assistant", "content": reply})
                st.session_state.pending_candidates = None
                st.session_state.pending_nutrients = []
                st.rerun()

    prompt = st.chat_input("Ask a nutrition question...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        q_low = prompt.lower()
        requested = list(dict.fromkeys(
            col for k, col in NUTRIENT_COLS.items() if re.search(rf"\b{re.escape(k)}\b", q_low)
        ))

        cands = retrieve_candidates(prompt, df, vec, matrix, simplicity, top_k=4)
        top1, top2 = cands.iloc[0], cands.iloc[1]

        # Confident single answer if clear margin; otherwise ask user to disambiguate
        if (top1["_score"] - top2["_score"]) >= 0.05 and top1["_sim"] >= 0.15:
            reply = _format_row(top1, requested)
            st.session_state.pending_candidates = None
        else:
            reply = "I found a few plausible CoFID entries — which one did you mean?"
            st.session_state.pending_candidates = cands.head(3)[["Food Code", "Food Name"]].to_dict("records")
            st.session_state.pending_nutrients = requested

        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()


if __name__ == "__main__":
    main()
