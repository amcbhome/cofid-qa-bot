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

ALIASES = {
    "porridge": "porridge oats",
    "oats": "porridge oats",
    "oatmeal": "porridge oats",
    "clover": "fat spread",
    "whitener": "coffee whitener",
    "sweetener": "sweeteners",
    "sweeteners": "sweeteners",
}

STOPWORDS = {
    "what", "are", "the", "nutrients", "nutrient", "nutrition", "info",
    "portion", "portions", "slice", "slices", "cup", "cups", "bowl",
    "two", "one", "some", "with", "made", "from", "and", "for", "how",
    "much", "many", "calories", "calorie", "kcal", "does", "have", "about",
    "give", "tell", "show", "get", "boiled", "fried", "raw", "cooked",
    "per", "day", "gram", "grams", "100g", "of", "in", "a", "an", "to",
}


@st.cache_data
def load_cofid(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def _fmt_num(val, suffix: str = ""):
    if pd.isna(val):
        return None
    if isinstance(val, float):
        return f"{val:.1f}{suffix}"
    return f"{val}{suffix}"


def _expand_aliases(text: str) -> str:
    out = text
    for alias, target in ALIASES.items():
        out = re.sub(rf"\b{re.escape(alias)}\b", target, out)
    return out


def _best_match(phrase: str, df: pd.DataFrame):
    expanded = _expand_aliases(phrase.lower())
    tokens = [
        t for t in re.findall(r"[a-z]+", expanded)
        if len(t) >= 3 and t not in STOPWORDS
    ]
    if not tokens:
        return None

    name_l = df["Food Name"].fillna("").str.lower()
    score = pd.Series(0, index=df.index)
    for tok in tokens:
        score += name_l.str.contains(rf"\b{re.escape(tok)}", regex=True).astype(int) * 2
        score += name_l.str.startswith(tok).astype(int) * 3

    hits = df.loc[score > 0].assign(_score=score[score > 0])
    if hits.empty:
        return None
    return hits.sort_values(["_score", "Food Name"], ascending=[False, True]).iloc[0]


def answer_question(question: str, df: pd.DataFrame) -> str:
    q = question.lower().strip()

    requested = list(dict.fromkeys(
        col for phrase, col in NUTRIENT_MAP.items()
        if phrase in q and col in df.columns
    ))

    parts = [p.strip() for p in re.split(r",|\band\b", q) if p.strip()]
    found = []
    seen_codes = set()

    for part in parts:
        row = _best_match(part, df)
        if row is not None and row["Food Code"] not in seen_codes:
            seen_codes.add(row["Food Code"])
            found.append(row)

    if not found:
        row = _best_match(q, df)
        if row is not None:
            found.append(row)
        else:
            return (
                "I couldn't spot a matching food in CoFID. "
                "Try *porridge*, *cheddar*, *salmon*, or *boiled egg, toast, coffee*."
            )

    lines = []
    for r in found:
        name = r["Food Name"]
        if requested:
            bits = []
            for col in requested:
                val = _fmt_num(r[col])
                if val is not None:
                    label = col.split(" (")[0].lower()
                    bits.append(f"{label} **{val}**")
            detail = ", ".join(bits) if bits else "no recorded value"
            lines.append(f"**{name}** (per 100g): {detail}.")
        else:
            kcal = _fmt_num(r["Energy (kcal) (kcal)"], " kcal")
            prot = _fmt_num(r["Protein (g)"], " g")
            fat = _fmt_num(r["Fat (g)"], " g")
            carb = _fmt_num(r["Carbohydrate (g)"], " g")
            fib = _fmt_num(r["AOAC fibre (g)"], " g")

            bits = [x for x in [
                f"**{kcal}**" if kcal else None,
                f"{prot} protein" if prot else None,
                f"{fat} fat" if fat else None,
                f"{carb} carbs" if carb else None,
                f"{fib} fibre" if fib else None,
            ] if x]
            lines.append(f"**{name}** (per 100g): {', '.join(bits)}.")

    if len(lines) == 1:
        return lines[0]
    return "Closest CoFID matches (per 100g):\n\n" + "\n".join(f"- {line}" for line in lines)


def main() -> None:
    st.title("📊 CoFID Nutrition Q&A Bot")
    st.caption("McCance & Widdowson (2021) — per 100g reference values")

    if not DATA_PATH.exists():
        st.error("Missing `data/cofid_foods.parquet`.")
        st.stop()

    df = load_cofid(DATA_PATH)

    with st.expander("Browse dataset", expanded=False):
        search = st.text_input("Filter by food name")
        view = df[df["Food Name"].str.contains(search, case=False, na=False)] if search else df
        st.dataframe(view.head(50), use_container_width=True, hide_index=True)

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Ask about a food or meal—for example *porridge* or *boiled egg, toast, coffee*.",
            }
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask a nutrition question...")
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
