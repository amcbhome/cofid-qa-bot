from pathlib import Path
import re
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="CoFID Nutrition Q&A Bot",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="collapsed",
)

DATA_PATH = Path(__file__).parent / "data" / "cofid_foods.parquet"

NUTRIENT_MAP = {
    "calorie": "Energy (kcal) (kcal)",
    "calories": "Energy (kcal) (kcal)",
    "kcal": "Energy (kcal) (kcal)",
    "energy": "Energy (kcal) (kcal)",
    "protein": "Protein (g)",
    "fat": "Fat (g)",
    "carb": "Carbohydrate (g)",
    "carbs": "Carbohydrate (g)",
    "carbohydrate": "Carbohydrate (g)",
    "sugar": "Total sugars (g)",
    "sugars": "Total sugars (g)",
    "fibre": "AOAC fibre (g)",
    "fiber": "AOAC fibre (g)",
    "iron": "Iron (mg)",
    "calcium": "Calcium (mg)",
    "sodium": "Sodium (mg)",
    "salt": "Sodium (mg)",
    "potassium": "Potassium (mg)",
    "magnesium": "Magnesium (mg)",
    "zinc": "Zinc (mg)",
    "vitamin d": "Vitamin D (µg)",
    "vitamin c": "Vitamin C (mg)",
    "folate": "Folate (µg)",
}


@st.cache_data
def load_cofid(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def answer_question(question: str, df: pd.DataFrame) -> str:
    q = question.lower().strip()
    tokens = [t for t in re.findall(r"[a-z0-9]+", q) if len(t) >= 3]

    # Match food rows
    if not tokens:
        return "Ask about a food and nutrient per 100g, e.g. *iron in rolled oats* or *calories in cheddar*."

    score = pd.Series(0, index=df.index)
    name_series = df["Food Name"].fillna("").str.lower()
    desc_series = df["Description"].fillna("").str.lower()
    for tok in tokens:
        score += name_series.str.contains(rf"\b{re.escape(tok)}", regex=True).astype(int) * 2
        score += desc_series.str.contains(re.escape(tok), regex=False).astype(int)

    top = df.loc[score > 0].assign(_score=score[score > 0]).sort_values("_score", ascending=False).head(5)
    if top.empty:
        return f"No CoFID entries matched **{question}**. Try a broader term like *oats*, *cheddar*, *salmon*, or *lentils*."

    # Check if a specific nutrient was requested
    requested_cols = [
        col for phrase, col in NUTRIENT_MAP.items()
        if phrase in q and col in df.columns
    ]
    requested_cols = list(dict.fromkeys(requested_cols))

    lines = [f"**Top CoFID matches (per 100g):**"]
    for _, r in top.iterrows():
        header = f"- **{r['Food Name']}** (`{r['Food Code']}`, Group `{r['Group']}`)"
        if requested_cols:
            vals = ", ".join(
                f"{c}: {r[c]}" for c in requested_cols if pd.notna(r[c])
            )
            lines.append(f"{header} — {vals or 'N/A'}")
        else:
            lines.append(
                f"{header} — {r['Energy (kcal) (kcal)']} kcal, "
                f"Protein {r['Protein (g)']} g, Fat {r['Fat (g)']} g, "
                f"Carbs {r['Carbohydrate (g)']} g, Fibre {r['AOAC fibre (g)']} g"
            )
    return "\n".join(lines)


def main() -> None:
    st.title("📊 CoFID Nutrition Q&A Bot")
    st.caption("Grounded in McCance & Widdowson (2021) — values per 100g")

    if not DATA_PATH.exists():
        st.error("Missing `data/cofid_foods.parquet`. Run `python prepare_data.py` first.")
        st.stop()

    df = load_cofid(DATA_PATH)

    with st.expander("Filter & browse dataset", expanded=False):
        search = st.text_input("Search food name")
        view = df[df["Food Name"].str.contains(search, case=False, na=False)] if search else df
        st.dataframe(view.head(50), use_container_width=True, hide_index=True)

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": f"Loaded **{len(df):,}** foods. Ask e.g. *protein and iron in lentils* or *vitamin d in salmon*.",
            }
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask about a food's nutrition...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        reply = answer_question(prompt, df)
        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)


if __name__ == "__main__":
    main()
