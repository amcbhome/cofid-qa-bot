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

# UK adult daily reference baselines (per 100g comparison; adjust in UI as needed)
BASE_TARGETS = {
    "Energy (kcal) (kcal)": (2000.0, "kcal", "energy"),
    "Protein (g)": (50.0, "g", "protein"),
    "Fat (g)": (70.0, "g", "fat"),
    "Carbohydrate (g)": (260.0, "g", "carbs"),
    "AOAC fibre (g)": (30.0, "g", "fibre"),
    "Iron (mg)": (8.7, "mg", "iron"),
    "Calcium (mg)": (700.0, "mg", "calcium"),
    "Sodium (mg)": (2400.0, "mg", "sodium"),
    "Vitamin D (µg)": (10.0, "µg", "vitamin D"),
    "Vitamin C (mg)": (40.0, "mg", "vitamin C"),
    "Folate (µg)": (200.0, "µg", "folate"),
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

    comma_penalty = names.str.count(",") * 0.015
    composite_penalty = names.str.contains(COMPOSITE_RE).astype(float) * 0.06
    simplicity = -(comma_penalty + composite_penalty)

    corpus = (names + " " + desc).tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    matrix = vec.fit_transform(corpus)
    return df, vec, matrix, simplicity.to_numpy()


def _pct_phrase(col: str, val: float, energy_target: float) -> str | None:
    if pd.isna(val) or col not in BASE_TARGETS:
        return None
    target, unit, label = BASE_TARGETS[col]
    if col == "Energy (kcal) (kcal)":
        target = energy_target
    pct = (float(val) / target) * 100.0
    return f"{float(val):.1f} {unit} (provides ~{pct:.0f}% of your daily reference intake of {label})"


def _format_row(row: pd.Series, requested_cols: list[str], energy_target: float) -> str:
    name = row["Food Name"]
    if requested_cols:
        phrases = []
        for col in requested_cols:
            if col in row.index and pd.notna(row[col]):
                p = _pct_phrase(col, row[col], energy_target)
                phrases.append(p if p else f"{col.split(' (')[0].lower()} {float(row[col]):.1f}")
        if not phrases:
            return f"**{name}** doesn't have a recorded figure for that nutrient per 100g."
        return f"Per 100g, **{name}** gives " + "; ".join(phrases) + "."

    summary_cols = [
        "Energy (kcal) (kcal)",
        "Protein (g)",
        "Fat (g)",
        "Carbohydrate (g)",
        "AOAC fibre (g)",
    ]
    bits = []
    for col in summary_cols:
        if col in row.index and pd.notna(row[col]):
            target, unit, label = BASE_TARGETS[col]
            t = energy_target if col == "Energy (kcal) (kcal)" else target
            pct = (float(row[col]) / t) * 100.0
            bits.append(f"**{float(row[col]):.1f} {unit}** {label} (~{pct:.0f}% RI)")
    return f"Per 100g, **{name}** provides " + ", ".join(bits) + "."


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
    st.caption("McCance & Widdowson (2021) — per 100g with approximate UK Reference Intake %")

    if not DATA_PATH.exists():
        st.error("Missing `data/cofid_foods.parquet`.")
        st.stop()

    with st.expander("Reference baseline", expanded=False):
        energy_target = st.radio(
            "Daily energy guide",
            options=[2000.0, 2500.0],
            format_func=lambda x: f"{int(x):,} kcal/day",
            horizontal=True,
        )

    df, vec, matrix, simplicity = load_data(DATA_PATH)

    st.session_state.setdefault(
        "messages",
        [{"role": "assistant", "content": "Ask about a food—e.g. *iron in porridge* or *boiled egg*."}],
    )
    st.session_state.setdefault("pending_candidates", None)
    st.session_state.setdefault("pending_nutrients", [])

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if st.session_state.pending_candidates is not None:
        st.caption("Closest CoFID matches — tap one:")
        for cand in st.session_state.pending_candidates:
            label = f"{cand['Food Name']} ({cand['Food Code']})"
            if st.button(label, key=f"pick_{cand['Food Code']}", use_container_width=True):
                row = df[df["Food Code"] == cand["Food Code"]].iloc[0]
                reply = _format_row(row, st.session_state.pending_nutrients, energy_target)
                st.session_state.messages.append({"role": "assistant", "content": reply})
                st.session_state.pending_candidates = None
                st.session_state.pending_nutrients = []
                st.rerun()

    prompt = st.chat_input("Ask a nutrition question...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        q_low = prompt.lower()
        requested = list(
            dict.fromkeys(
                col for k, col in NUTRIENT_COLS.items() if re.search(rf"\b{re.escape(k)}\b", q_low)
            )
        )

        cands = retrieve_candidates(prompt, df, vec, matrix, simplicity, top_k=4)
        top1, top2 = cands.iloc[0], cands.iloc[1]

        if (top1["_score"] - top2["_score"]) >= 0.05 and top1["_sim"] >= 0.15:
            reply = _format_row(top1, requested, energy_target)
            st.session_state.pending_candidates = None
        else:
            reply = "I spotted a few plausible CoFID matches—which one did you mean?"
            st.session_state.pending_candidates = cands.head(3)[["Food Code", "Food Name"]].to_dict("records")
            st.session_state.pending_nutrients = requested

        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()


if __name__ == "__main__":
    main()
