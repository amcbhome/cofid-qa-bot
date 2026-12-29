from pathlib import Path
import re
import altair as alt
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

NUTRIENT_META = {
    "Energy (kcal) (kcal)": ("kcal", "energy"),
    "Fat (g)": ("g", "fat"),
    "Carbohydrate (g)": ("g", "carbs"),
    "AOAC fibre (g)": ("g", "fibre"),
    "Protein (g)": ("g", "protein"),
    "Total sugars (g)": ("g", "sugars"),
    "Sodium (mg)": ("mg", "sodium"),
    "Iron (mg)": ("mg", "iron"),
    "Calcium (mg)": ("mg", "calcium"),
    "Potassium (mg)": ("mg", "potassium"),
    "Magnesium (mg)": ("mg", "magnesium"),
    "Zinc (mg)": ("mg", "zinc"),
    "Vitamin D (µg)": ("µg", "vitamin D"),
    "Vitamin C (mg)": ("mg", "vitamin C"),
    "Folate (µg)": ("µg", "folate"),
}

# Separate reference-baseline profiles joined at summary time (CoFID remains per-100g)
REFERENCE_PROFILES = {
    "50+ Male (UK RNI)": {
        "label": "UK 50+ Male RNI",
        "targets": {
            "Energy (kcal) (kcal)": 2000.0,
            "Fat (g)": 70.0,
            "Carbohydrate (g)": 260.0,
            "AOAC fibre (g)": 30.0,
            "Protein (g)": 53.3,
            "Total sugars (g)": 90.0,
            "Sodium (mg)": 2400.0,
            "Iron (mg)": 8.7,
            "Calcium (mg)": 700.0,
            "Potassium (mg)": 3500.0,
            "Magnesium (mg)": 300.0,
            "Zinc (mg)": 9.5,
            "Vitamin D (µg)": 10.0,
            "Vitamin C (mg)": 40.0,
            "Folate (µg)": 200.0,
        },
    },
    "50+ Female (UK RNI)": {
        "label": "UK 50+ Female RNI",
        "targets": {
            "Energy (kcal) (kcal)": 2000.0,
            "Fat (g)": 70.0,
            "Carbohydrate (g)": 260.0,
            "AOAC fibre (g)": 30.0,
            "Protein (g)": 46.5,
            "Total sugars (g)": 90.0,
            "Sodium (mg)": 2400.0,
            "Iron (mg)": 8.7,
            "Calcium (mg)": 700.0,
            "Potassium (mg)": 3500.0,
            "Magnesium (mg)": 270.0,
            "Zinc (mg)": 7.0,
            "Vitamin D (µg)": 10.0,
            "Vitamin C (mg)": 40.0,
            "Folate (µg)": 200.0,
        },
    },
    "19–50 Male (UK RNI)": {
        "label": "UK 19–50 Male RNI",
        "targets": {
            "Energy (kcal) (kcal)": 2500.0,
            "Fat (g)": 95.0,
            "Carbohydrate (g)": 333.0,
            "AOAC fibre (g)": 30.0,
            "Protein (g)": 55.5,
            "Total sugars (g)": 90.0,
            "Sodium (mg)": 2400.0,
            "Iron (mg)": 8.7,
            "Calcium (mg)": 700.0,
            "Potassium (mg)": 3500.0,
            "Magnesium (mg)": 300.0,
            "Zinc (mg)": 9.5,
            "Vitamin D (µg)": 10.0,
            "Vitamin C (mg)": 40.0,
            "Folate (µg)": 200.0,
        },
    },
    "Adult Label RI (Generic)": {
        "label": "Generic Adult Label RI",
        "targets": {
            "Energy (kcal) (kcal)": 2000.0,
            "Fat (g)": 70.0,
            "Carbohydrate (g)": 260.0,
            "AOAC fibre (g)": 30.0,
            "Protein (g)": 50.0,
            "Total sugars (g)": 90.0,
            "Sodium (mg)": 2400.0,
            "Iron (mg)": 14.0,
            "Calcium (mg)": 800.0,
            "Potassium (mg)": 2000.0,
            "Magnesium (mg)": 375.0,
            "Zinc (mg)": 10.0,
            "Vitamin D (µg)": 5.0,
            "Vitamin C (mg)": 80.0,
            "Folate (µg)": 200.0,
        },
    },
}

SUMMARY_COLS = [
    "Energy (kcal) (kcal)",
    "Fat (g)",
    "Carbohydrate (g)",
    "AOAC fibre (g)",
    "Protein (g)",
]

TABLE_COLS = [
    ("Energy (kcal) (kcal)", "Energy"),
    ("Fat (g)", "Fat"),
    ("Carbohydrate (g)", "Carbs"),
    ("AOAC fibre (g)", "Fibre"),
    ("Protein (g)", "Protein"),
]

FOOD_CODE_OVERRIDES = {
    "pouch pilau rice": "11-968",
    "pilau rice": "11-968",
    "plain naan": "11-973",
}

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
        return [(q, 100.0, "100g", False)]

    items = []
    for chunk in chunks:
        has_pouch = bool(re.search(r"\bpouch\b", chunk))
        m_grams = re.search(r"(\d+(?:\.\d+)?)\s*(g|grams?|ml)\b", chunk)
        if m_grams:
            grams = float(m_grams.group(1))
            phrase = re.sub(r"\b(no rice|chilled|pouch|pack|tray)\b", " ", chunk)
            phrase = re.sub(r"\d+(?:\.\d+)?\s*(g|grams?|ml)\b", " ", phrase).strip()
            note = f"{grams:.0f}g, pouch basis" if has_pouch else f"{grams:.0f}g"
            items.append((phrase or chunk, grams, note, has_pouch))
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
        clean_phrase_key = re.sub(r"\bpouch\b", " ", clean_phrase).strip()
        matched_default = next((g for k, g in DEFAULT_ITEM_GRAMS.items() if k in clean_phrase), None)
        if matched_default is not None:
            grams = count * matched_default
            basis = ", pouch basis" if has_pouch else ""
            note = (
                f"{count:g}× est. (~{grams:.0f}g total{basis})"
                if count != 1.0
                else f"~{grams:.0f}g est.{basis}"
            )
            items.append((clean_phrase_key or phrase, grams, note, True))
        else:
            grams = count * 100.0
            note = f"{count:g}× 100g" if count != 1.0 else "100g"
            items.append((clean_phrase_key or phrase, grams, note, False))

    return items


def build_active_profile(profile_key: str, energy_override: float | None) -> dict:
    base = REFERENCE_PROFILES[profile_key]
    targets = dict(base["targets"])
    label = base["label"]
    if energy_override is not None:
        targets["Energy (kcal) (kcal)"] = energy_override
        label = f"{label}, {int(energy_override):,} kcal guide"
    return {"label": label, "targets": targets}


def _pct_profile(col: str, value: float, profile: dict) -> str:
    target = profile["targets"].get(col)
    if not target:
        return ""
    pct = (value / target) * 100.0
    return f" (~{pct:.0f}%)"


def _scale_row(row: pd.Series, grams: float) -> dict[str, float | None]:
    factor = grams / 100.0
    out: dict[str, float | None] = {}
    for col in NUTRIENT_META:
        val = row.get(col)
        out[col] = float(val) * factor if col in row.index and pd.notna(val) else None
    return out


def _classify_bar_status(col: str, pct: float) -> str:
    if col == "Protein (g)":
        return "Above RNI floor" if pct > 100.0 else "Within RNI floor"
    return "Over 100%" if pct > 100.0 else "Within 100%"


def _format_single_item(
    row: pd.Series,
    grams: float,
    note: str,
    requested_cols: list[str],
    profile: dict,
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
        unit, label = NUTRIENT_META.get(col, ("", col.split(" (")[0].lower()))
        parts.append(f"**{val:.1f} {unit}** {label}{_pct_profile(col, val, profile)}")

    body = ", ".join(parts) if parts else "no recorded figures for the requested nutrients"
    return f"**{name}** (`{code}`, {note}): {body} *(vs. {profile['label']})*."


def _build_meal_chart_payload(
    entries: list[tuple[pd.Series, float, str, bool]],
    cols: list[str],
    profile: dict,
) -> dict:
    totals = {col: 0.0 for col in cols}
    has_any = {col: False for col in cols}
    item_energy = []

    for row, grams, note, _ in entries:
        scaled = _scale_row(row, grams)
        for col in cols:
            val = scaled.get(col)
            if val is not None:
                totals[col] += val
                has_any[col] = True
        kcal_val = scaled.get("Energy (kcal) (kcal)")
        if kcal_val is not None:
            item_energy.append(
                {
                    "Item": f"{row['Food Name']} ({note})",
                    "kcal": float(kcal_val),
                }
            )

    bar_rows = []
    label_lookup = dict(TABLE_COLS)
    for col in cols:
        target = profile["targets"].get(col)
        if has_any[col] and target:
            val = totals[col]
            unit, _ = NUTRIENT_META.get(col, ("", ""))
            pct = (val / target) * 100.0
            status = _classify_bar_status(col, pct)
            bar_rows.append(
                {
                    "Nutrient": label_lookup.get(col, col.split(" (")[0]),
                    "Pct": round(pct, 1),
                    "Status": status,
                    "Detail": f"{val:.1f} / {target:.1f} {unit} ({pct:.0f}% — {status})",
                }
            )

    energy_target = float(profile["targets"].get("Energy (kcal) (kcal)", 2000.0))
    meal_kcal = float(totals.get("Energy (kcal) (kcal)", 0.0))
    remaining_kcal = max(energy_target - meal_kcal, 0.0)

    return {
        "profile_label": profile["label"],
        "bar_rows": bar_rows,
        "energy_target": energy_target,
        "meal_kcal": meal_kcal,
        "remaining_kcal": remaining_kcal,
        "item_energy": item_energy,
    }


def _format_meal(
    entries: list[tuple[pd.Series, float, str, bool]],
    requested_cols: list[str],
    profile: dict,
) -> tuple[str, dict, str]:
    cols = requested_cols if requested_cols else [c for c, _ in TABLE_COLS]
    headers = [label for col, label in TABLE_COLS if col in cols]
    if not headers:
        cols = list(SUMMARY_COLS)
        headers = [col.split(" (")[0] for col in cols]

    totals = {col: 0.0 for col in cols}
    has_any = {col: False for col in cols}

    header_row = "| Item (CoFID Code & Portion) | " + " | ".join(headers) + " |"
    align_row = "|:---|" + "|".join([":---:"] * len(headers)) + "|"
    rows = [header_row, align_row]

    for row, grams, note, _ in entries:
        scaled = _scale_row(row, grams)
        cells = []
        for col in cols:
            val = scaled.get(col)
            if val is not None:
                totals[col] += val
                has_any[col] = True
                unit, _ = NUTRIENT_META.get(col, ("", ""))
                cells.append(f"{val:.1f} {unit}".strip())
            else:
                cells.append("—")
        item_label = f"{row['Food Name']} (`{row['Food Code']}`, {note})"
        rows.append(f"| {item_label} | " + " | ".join(cells) + " |")

    total_cells = []
    pct_cells = []
    for col in cols:
        if has_any[col]:
            val = totals[col]
            unit, _ = NUTRIENT_META.get(col, ("", ""))
            total_cells.append(f"**{val:.1f} {unit}**".strip())
            target = profile["targets"].get(col)
            if target:
                pct_cells.append(f"**~{(val / target) * 100.0:.0f}%**")
            else:
                pct_cells.append("—")
        else:
            total_cells.append("—")
            pct_cells.append("—")

    rows.append("| **Meal Total** | " + " | ".join(total_cells) + " |")
    rows.append(f"| **% of {profile['label']}** | " + " | ".join(pct_cells) + " |")

    health_note = (
        "100%+ protein is not a problem as it sits above a population RNI floor rather than a "
        "toxicity limit; your remaining quota on fat, energy, and fibre is usually the tighter "
        "practical check—however, single-meal figures still depend on the rest of your day and "
        "any personal medical advice."
    )
    markdown = "\n".join(rows)
    chart_payload = _build_meal_chart_payload(entries, cols, profile)
    return markdown, chart_payload, health_note


def _render_meal_charts(payload: dict, msg_idx: int) -> None:
    bar_rows = payload.get("bar_rows") or []
    if not bar_rows:
        return

    st.caption(f"% of daily baseline vs. 100% — {payload['profile_label']}")
    bar_df = pd.DataFrame(bar_rows)
    bars = (
        alt.Chart(bar_df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("Nutrient:N", sort=None, title=None),
            x=alt.X("Pct:Q", title="% of daily baseline"),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["Within 100%", "Within RNI floor", "Above RNI floor", "Over 100%"],
                    range=["#2b7bba", "#4c9a8a", "#2e7d5b", "#d95f02"],
                ),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=["Nutrient:N", "Detail:N"],
        )
    )
    ref_line = (
        alt.Chart(pd.DataFrame({"x": [100.0]}))
        .mark_rule(strokeDash=[5, 4], color="#666666")
        .encode(x="x:Q")
    )
    st.altair_chart((bars + ref_line).properties(height=230), width="stretch")

    if st.checkbox("Show energy pie chart", key=f"pie_toggle_{msg_idx}", value=False):
        mode = st.radio(
            "Pie breakdown",
            options=["Daily guide (meal vs. remaining)", "Meal item kcal shares"],
            horizontal=True,
            key=f"pie_mode_{msg_idx}",
        )
        if mode == "Daily guide (meal vs. remaining)":
            pie_df = pd.DataFrame(
                [
                    {"Slice": "This meal", "kcal": payload["meal_kcal"]},
                    {"Slice": "Remaining guide", "kcal": payload["remaining_kcal"]},
                ]
            )
        else:
            pie_df = pd.DataFrame(payload.get("item_energy") or [])
            if not pie_df.empty:
                pie_df = pie_df.rename(columns={"Item": "Slice"})

        if not pie_df.empty and pie_df["kcal"].sum() > 0:
            pie = (
                alt.Chart(pie_df)
                .mark_arc(innerRadius=0)
                .encode(
                    theta=alt.Theta("kcal:Q"),
                    color=alt.Color("Slice:N", legend=alt.Legend(title=None)),
                    tooltip=["Slice:N", alt.Tooltip("kcal:Q", format=".0f")],
                )
                .properties(height=230)
            )
            st.altair_chart(pie, width="stretch")


def main() -> None:
    st.title("📊 CoFID Nutrition Q&A Bot")
    st.caption("McCance & Widdowson (2021) — per-100g food data joined with selectable UK reference profiles")

    if not DATA_PATH.exists():
        st.error("Missing `data/cofid_foods.parquet`.")
        st.stop()

    with st.expander("Reference baseline & dataset", expanded=False):
        profile_key = st.selectbox(
            "Age & sex reference profile",
            options=list(REFERENCE_PROFILES.keys()),
            index=0,
        )
        energy_mode = st.radio(
            "Daily energy guide",
            options=["Profile default", "2,000 kcal", "2,500 kcal"],
            horizontal=True,
        )
        energy_override = {
            "Profile default": None,
            "2,000 kcal": 2000.0,
            "2,500 kcal": 2500.0,
        }[energy_mode]

        df, vec, matrix, simplicity = load_data(DATA_PATH)
        search = st.text_input("Filter foods")
        view = df[df["Food Name"].str.contains(search, case=False, na=False)] if search else df
        st.dataframe(view.head(25), width="stretch", hide_index=True)

    if "df" not in locals():
        profile_key = "50+ Male (UK RNI)"
        energy_override = None
        df, vec, matrix, simplicity = load_data(DATA_PATH)

    profile = build_active_profile(profile_key, energy_override)

    st.session_state.setdefault(
        "messages",
        [
            {
                "role": "assistant",
                "content": (
                    "Ask about a food or meal—for example *400g chicken tikka masala plus two plain naan "
                    "and pouch pilau rice*."
                ),
                "chart": None,
                "note": None,
            }
        ],
    )
    st.session_state.setdefault("pending_meal", None)
    st.session_state.setdefault("pending_slot", 0)
    st.session_state.setdefault("pending_nutrients", [])

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("note"):
                st.caption(msg["note"])
            if msg.get("chart"):
                _render_meal_charts(msg["chart"], idx)

    if st.session_state.pending_meal is not None:
        meal_state = st.session_state.pending_meal
        slot = st.session_state.pending_slot
        item = meal_state[slot]
        st.caption(f"Choose CoFID match for **{item['phrase']}** ({item['note']}):")
        for cand in item["candidates"]:
            label = f"{cand['Food Name']} ({cand['Food Code']})"
            if st.button(label, key=f"pick_{slot}_{cand['Food Code']}", width="stretch"):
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
                    if len(entries) == 1:
                        row, grams, note, _ = entries[0]
                        reply = _format_single_item(
                            row, grams, note, st.session_state.pending_nutrients, profile
                        )
                        chart_payload = None
                        health_note = None
                    else:
                        reply, chart_payload, health_note = _format_meal(
                            entries, st.session_state.pending_nutrients, profile
                        )
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": reply,
                            "chart": chart_payload,
                            "note": health_note,
                        }
                    )
                    st.session_state.pending_meal = None
                    st.session_state.pending_slot = 0
                    st.session_state.pending_nutrients = []
                st.rerun()

    prompt = st.chat_input("Ask a nutrition question...")
    if prompt:
        st.session_state.messages.append(
            {"role": "user", "content": prompt, "chart": None, "note": None}
        )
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
            override_code = FOOD_CODE_OVERRIDES.get(phrase)
            override_df = df[df["Food Code"] == override_code] if override_code else pd.DataFrame()
            if not override_df.empty:
                top1 = override_df.iloc[0]
                cands = pd.DataFrame([top1])
                confident = True
            else:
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

        chart_payload = None
        health_note = None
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
            if len(entries) == 1:
                row, grams, note, _ = entries[0]
                reply = _format_single_item(row, grams, note, requested, profile)
            else:
                reply, chart_payload, health_note = _format_meal(entries, requested, profile)
            st.session_state.pending_meal = None

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": reply,
                "chart": chart_payload,
                "note": health_note,
            }
        )
        st.rerun()


if __name__ == "__main__":
    main()
