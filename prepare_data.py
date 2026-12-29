from pathlib import Path
import pandas as pd

XLSX_PATH = Path("McCance_Widdowsons_Composition_of_Foods_Integrated_Dataset_2021..xlsx")
OUT_PATH = Path("data/cofid_foods.parquet")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

prox = pd.read_excel(XLSX_PATH, sheet_name="1.3 Proximates")
ino = pd.read_excel(XLSX_PATH, sheet_name="1.4 Inorganics").rename(columns={" ": "Food Code"})
vit = pd.read_excel(XLSX_PATH, sheet_name="1.5 Vitamins")

prox_cols = [
    "Food Code", "Food Name", "Description", "Group",
    "Energy (kcal) (kcal)", "Energy (kJ) (kJ)",
    "Protein (g)", "Fat (g)", "Carbohydrate (g)",
    "Total sugars (g)", "AOAC fibre (g)", "Cholesterol (mg)",
]
ino_cols = [
    "Food Code", "Sodium (mg)", "Potassium (mg)",
    "Calcium (mg)", "Magnesium (mg)", "Iron (mg)", "Zinc (mg)",
]
vit_cols = [
    "Food Code", "Vitamin D (µg)", "Vitamin E (mg)",
    "Thiamin (mg)", "Riboflavin (mg)", "Vitamin C (mg)", "Folate (µg)",
]

df = (
    prox[prox_cols]
    .merge(ino[ino_cols], on="Food Code", how="left")
    .merge(vit[vit_cols], on="Food Code", how="left")
)
df["Food Code"] = df["Food Code"].astype(str).str.strip()
df = df.dropna(subset=["Food Name"]).reset_index(drop=True)

df.to_parquet(OUT_PATH, index=False)
print(f"Saved {len(df)} rows to {OUT_PATH}")
