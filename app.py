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

# UK adult daily reference baselines (per-100g scaled comparisons)
BASE_TARGETS = {
    "Energy (kcal) (kcal)": (2000.0, "kcal", "energy"),
    "Fat (g)": (70.0, "g", "fat"),
    "Carbohydrate (g)": (260.0, "g", "carbs"),
    "AOAC fibre (g)": (30.0, "g", "fibre"),
    "Protein (g)": (50.0, "g", "protein"),
    "Total sugars (g)": (90.0, "g", "sugars"),
    "Sodium (mg)": (2400.0, "mg", "sodium"),
    "Iron (mg)": (8.7, "mg", "iron"),
    "Calcium (mg)": (700.0, "mg", "calcium"),
    "Potassium (mg)": (3500.0, "mg", "potassium"),
    "Magnesium (mg)": (300.0, "mg", "magnesium"),
    "Zinc (mg)": (9.5, "mg", "zinc"),
    "Vitamin D (µg)": (10.0, "µg", "vitamin D"),
    "Vitamin C (mg)": (40.0, "mg", "vitamin C"),
    "Folate (µg)": (200.0, "µg", "folate"),
}

SUMMARY_COLS = [
    "Energy (kcal) (kcal)",
    "Fat (g)",
    "Carbohydrate (g)",
    "AOAC fibre (g)",
    "Protein (g)",
]

COMPOSITE_RE = re.compile(
    r"\b(sandwich|curry|pie|pizza|takeaway|battered|roast|casserole|stew|fu yung|salad)\b",
    re.I,
)

NUMBER_WORDS = {
    "a": 1.0,
    "an": 1.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
}

DEFAULT_ITEM_GRAMS = {
    "naan": 130.0,
    "chapati": 60.0,
    "pilau": 250.0,
    "rice": 250.0,
    "pouch": 250.0,
}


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


def retrieve_candidates(query: str, df: pd.DataFrame, vec, matrix, simplicity, top_k: int = 4) -> pd.DataFrame:
    qv = vec.transform([query])
    sims = cosine_similarity(qv, matrix).ravel()
    scores = sims + simplicity
    idx = np.argsort(-scores)[:top_k]
    out = df.iloc[idx].copy()
    out["_score"] = scores[idx]
    out["_sim"] = sims[idx]
    return out


def split_meal_items(question: str) -> list[tuple[str, float, str, bool]]:
    """Return [(cleaned_phrase, grams, note, is_estimated), ...] for single or multi-item prompts."""
    q = re.sub(
        r"^(what('s| is)|how much|nutrition( for| of)?|meal(:)?|consisting( of)?)\s+",
        "",
        question.lower().strip(),
    )
    chunks = [c.strip() for c in re.split(r",|\bplus\b|\bwith\b|\band\b", q) if c.strip()]
    if not chunks:
        return [(q, 100.0, "100g ref", False)]

    items = []
    for chunk in chunks:
        m_grams = re.search(r"(\d+(?:\.\d+)?)\s*(g|grams?|ml)\b", chunk)
        if m_grams:
            grams = float(m_grams.group(1))
            phrase = re.sub(r"\b(no rice|chilled|pouch|pack|tray)\b", " ", chunk)
            phrase = re.sub(r"\d+(?:\.\d+)?\s*(g|grams?|ml)\b", " ", phrase).strip()
            items.append((phrase or chunk, grams, f"{grams:.0f}g", False))
            continue

        m_mult = re.match(
            r"^(?:(\d+(?:\.\d+)?)|(" + "|".join(NUMBER_WORDS) + r"))\s*(?:x\s*)?(.+)$",
            chunk,
        )
        count = 1.0
        phrase = chunk
        if m_mult:
            num_str, word_str, rest = m_mult.groups()
            count = float(num_str) if num_str else NUMBER_WORDS[word_str]
            phrase = rest.strip()

        clean_phrase = re.sub(r"\b(no rice|chilled|pack|tray)\b", " ", phrase).strip()
        matched_default = next((g for k, g in DEFAULT_ITEM_GRAMS.items() if k in clean_phrase), None)
        if matched_default is not None:
            grams = count * matched_default
            items.append((clean_phrase or phrase, grams, f"{count:g}× ~{grams:.0f}g est.", True))
        else:
            grams = count * 100.0
            note = f"{count:g}× 100g ref" if count != 1.0 else "100g ref"
            items.append((clean_phrase or phrase, grams, note, False))

    return items


def _pct_ri(col: str, value: float, energy_target: float) -> str:
    if col not in BASE_TARGETS:
        return ""
    target, _, _ = BASE_TARGETS[col]
    denom = energy_target if col == "Energy (kcal) (kcal)" else target
    pct = (value / denom) * 100.0
    return f" (~{pct:.0f}% RI)"


def _scale_row(row: pd.Series, grams: float) -> dict[str, float | None]:
    factor = grams / 100.0
    out: dict[str, float | None] = {}
    for col in BASE_TARGETS:
        val = row.get(col)
        out[col] = float(val) * factor if col in row.index and pd.notna(val) else None
    return out


def _format_single_item(
    row: pd.Series,
    grams: float,
    note: str,
    requested_cols: list[str],
    energy_target: float,
) -> str:
    scaled = _scale_row(row, grams)
    name = row["Food Name"]
    code = row["Food Code"]

    cols = requested_cols if requested_cols else [c for c in SUMMARY_COLS if c in row.index]
    parts = []
    for col in cols:
        val = scaled.get(col)
        if val is None:
            continue
        target, unit, label = BASE_TARGETS.get(col, (1.0, "", col.split(" (")[0].lower()))
        _ = target
        parts.append(f"**{val:.1f} {unit}** {label}{_pct_ri(col, val, energy_target)}")

    body = ", ".join(parts) if parts else "no recorded figures for the requested nutrients"
    return f"**{name}** (`{code}`, {note}): {body}."


def _format_meal(
    entries: list[tuple[pd.Series, float, str, bool]],
    requested_cols: list[str],
    energy_target: float,
) -> str:
    cols = requested_cols if requested_cols else [c for c in SUMMARY_COLS]
    totals = {col: 0.0 for col in cols}
    has_any = {col: False for col in cols}
    lines = []
    any_est = False

    for row, grams, note, is_est in entries:
        any_est = any_est or is_est
        scaled = _scale_row(row, grams)
        parts = []
        for col in cols:
            val = scaled.get(col)
            if val is not None:
                totals[col] += val
                has_any[col] = True
                _, unit, label = BASE_TARGETS.get(col, (1.0, "", col.split(" (")[0].lower()))
                parts.append(f"{val:.1f} {unit} {label}")
        summary = ", ".join(parts) if parts else "no numeric data"
        lines.append(f"- **{row['Food Name']}** (`{row['Food Code']}`, {note}) — {summary}")

    total_bits = []
    for col in cols:
        if has_any[col]:
            val = totals[col]
            _, unit, label = BASE_TARGETS.get(col, (1.0, "", col.split(" (")[0].lower()))
            total_bits.append(f"**{val:.1f} {unit}** {label}{_pct_ri(col, val, energy_target)}")

    footer = "Includes rough portion estimates for unweighed items." if any_est else "Scaled from CoFID per-100g entries."
    return (
        "Meal breakdown:\n"
        + "\n".join(lines)
        + "\n\n**Meal total:** "
        + (", ".join(total_bits) if total_bits else "insufficient numeric data")
        + f"\n\n*{footer}*"
    )


def main() -> None:
    st.title("📊 CoFID Nutrition Q&A Bot")
    st.caption("McCance & Widdowson (2021) — scaled from per-100g reference values with UK RI guides")

    if not DATA_PATH.exists():
        st.error("Missing `data/cofid_foods.parquet`.")
        st.stop()

    with st.expander("Reference baseline & dataset", expanded=False):
        energy_target = st.radio(
            "Daily energy guide",
            options=[2000.0, 2500.0],
            format_func=lambda x: f"{int(x):,} kcal/day",
            horizontal=True,
        )
        df, vec, matrix, simplicity = load_data(DATA_PATH)
        search = st.text_input("Filter foods")
        view = df[df["Food Name"].str.contains(search, case=False, na=False)] if search else df
        st.dataframe(view.head(25), use_container_width=True, hide_index=True)

    if "df" not in locals():
        df, vec, matrix, simplicity = load_data(DATA_PATH)

    st.session_state.setdefault(
        "messages",
        [
            {
                "role": "assistant",
                "content": (
                    "Ask about a food or meal—for example *400g chicken tikka masala plus two plain naan "
                    "and pouch pilau rice*."
                ),
            }
        ],
    )
    st.session_state.setdefault("pending_meal", None)
    st.session_state.setdefault("pending_slot", 0)
    st.session_state.setdefault("pending_nutrients", [])

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Per-item disambiguation when any component of a query is ambiguous
    if st.session_state.pending_meal is not None:
        meal_state = st.session_state.pending_meal
        slot = st.session_state.pending_slot
        item = meal_state[slot]
        st.caption(f"Choose CoFID match for **{item['phrase']}** ({item['note']}):")
        for cand in item["candidates"]:
            label = f"{cand['Food Name']} ({cand['Food Code']})"
            if st.button(label, key=f"pick_{slot}_{cand['Food Code']}", use_container_width=True):
                row = df[df["Food Code"] == cand["Food Code"]].iloc[0]
                item["selected_row"] = row
                next_slot = next(
                    (i for i, it in enumerate(meal_state) if it["selected_row"] is None),
                    None,
                )
                if next_slot is not None:
                    st.session_state.pending_slot = next_slot
                else:
                    entries = [
                        (it["selected_row"], it["grams"], it["note"], it["is_est"])
                        for it in meal_state
                    ]
                    reply = (
                        _format_single_item(*entries[0], st.session_state.pending_nutrients, energy_target)
                        if len(entries) == 1
                        else _format_meal(entries, st.session_state.pending_nutrients, energy_target)
                    )
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                    st.session_state.pending_meal = None
                    st.session_state.pending_slot = 0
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

        parsed = split_meal_items(prompt)
        meal_state = []
        ambiguous_idx = None

        for idx, (phrase, grams, note, is_est) in enumerate(parsed):
            cands = retrieve_candidates(phrase, df, vec, matrix, simplicity, top_k=4)
            top1, top2 = cands.iloc[0], cands.iloc[1]
            confident = (top1["_score"] - top2["_score"]) >= 0.05 and top1["_sim"] >= 0.15
            meal_state.append(
                {
                    "phrase": phrase,
                    "grams": grams,
                    "note": note,
                    "is_est": is_est,
                    "candidates": cands.head(3)[["Food Code", "Food Name"]].to_dict("records"),
                    "selected_row": top1 if confident else None,
                }
            )
            if not confident and ambiguous_idx is None:
                ambiguous_idx = idx

        if ambiguous_idx is not None:
            st.session_state.pending_meal = meal_state
            st.session_state.pending_slot = ambiguous_idx
            st.session_state.pending_nutrients = requested
            reply = (
                f"I found a few plausible CoFID matches for **{meal_state[ambiguous_idx]['phrase']}** "
                "—tap one to finish the calculation."
            )
        else:
            entries = [
                (it["selected_row"], it["grams"], it["note"], it["is_est"])
                for it in meal_state
            ]
            reply = (
                _format_single_item(*entries[0], requested, energy_target)
                if len(entries) == 1
                else _format_meal(entries, requested, energy_target)
            )
            st.session_state.pending_meal = None

        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()


if __name__ == "__main__":
    main()
