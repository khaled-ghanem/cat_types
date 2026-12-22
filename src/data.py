"""Loading, cleaning and (deterministic) encoding of the mastitis workbook.

Design notes
------------
* All predictors are categorical (no continuous measurements). Encoding is a
  fixed, pre-specified mapping (codebook below): it estimates no parameters
  from the data, so applying it before the train/test split cannot leak
  information. Everything that *learns* from data (scaling, tuning, feature
  selection) is fitted inside training folds only (see nested.py).
* Text values are stripped and lower-cased. In the raw workbook the
  sub-clinical group was entered with different capitalisation ("cow" vs
  "Cow", "egyptian" vs "Egyptian", "bad" vs "Bad", ...). Left uncorrected, the
  letter case alone identifies the class -> target leakage.
"""
import numpy as np
import pandas as pd

from .config import DATA_FILE, TASKS

RAW_TO_CLEAN = {
    "Species.": "Species", "Breed.": "Breed", "Age": "Age", "Location": "Location",
    "Season": "Season", "Breeding.system": "Breeding_system", "Hygien": "Hygiene",
    "Feeding.system": "Feeding_system", "Milking.system": "Milking_system",
    "Milking.day": "Milking_day", "Parity": "Parity", "Cattle.farm": "Cattle_farm",
    "Status": "Status", "Infection_type": "Infection_type",
}
SHARED_VARS = ["Species", "Breed", "Age", "Location", "Season", "Breeding_system", "Hygiene",
               "Feeding_system", "Milking_system", "Milking_day", "Parity", "Cattle_farm"]
PATHOGENS = ["Coryne", "Staphylococci", "CNS", "Streptococci", "Mycoplasma.bovis.",
             "E.coli.", "Pseudomonas", "Klebsellia"]
PATHOGEN_LABELS = {"Coryne": "Path_Corynebacterium", "Staphylococci": "Path_Staphylococci",
                   "CNS": "Path_CNS", "Streptococci": "Path_Streptococci",
                   "Mycoplasma.bovis.": "Path_Mycoplasma_bovis", "E.coli.": "Path_E_coli",
                   "Pseudomonas": "Path_Pseudomonas", "Klebsellia": "Path_Klebsiella"}

# ---------------------------------------------------------------------------
# Codebook: model feature -> (source variable, level coded as 1)
#   Species is NOT encoded: it is fully determined by Breed (buffalo <=> Egyptian).
#   Milking_system is NOT encoded: it is identical to Breeding_system
#   (farm <=> machine, backyard <=> manual in all 547 animals).
# ---------------------------------------------------------------------------
CODEBOOK = {
    "Breed_Friesian": ("Breed", "friesian"),
    "Breed_Native": ("Breed", "native"),
    "Breed_Mixed_native": ("Breed", "mixed native"),
    "Breed_Simmental": ("Breed", "simmental"),
    "Breed_Moblih": ("Breed", "moblih"),
    "Breed_Egyptian_buffalo": ("Breed", "egyptian"),
    "Age_5_9y": ("Age", "5-9y"),
    "Location_Sharkia": ("Location", "sharkia"),
    "Season_Autumn": ("Season", "autumn"),
    "Season_Spring": ("Season", "spring"),
    "Season_Summer": ("Season", "summer"),
    "Season_Winter": ("Season", "winter"),
    "Farm_machine_milking": ("Breeding_system", "farm"),
    "Hygiene_bad": ("Hygiene", "bad"),
    "Feeding_bad": ("Feeding_system", "bad"),
    "Milking_day_3": ("Milking_day", 3),
    "Parity_ge4": ("Parity", ">=4"),
    "Cattle_farm_ge300": ("Cattle_farm", ">=300"),
}
BASE_FEATURES = list(CODEBOOK)

# Human-readable labels for figures/tables
FEATURE_LABELS = {
    "Breed_Friesian": "Breed: Friesian", "Breed_Native": "Breed: Native",
    "Breed_Mixed_native": "Breed: Mixed native", "Breed_Simmental": "Breed: Simmental",
    "Breed_Moblih": "Breed: Moblih", "Breed_Egyptian_buffalo": "Breed: Egyptian (buffalo)",
    "Age_5_9y": "Age 5–9 y", "Location_Sharkia": "Location: Sharkia",
    "Season_Autumn": "Season: Autumn", "Season_Spring": "Season: Spring",
    "Season_Summer": "Season: Summer", "Season_Winter": "Season: Winter",
    "Farm_machine_milking": "Farm system / machine milking",
    "Hygiene_bad": "Hygiene: bad", "Feeding_bad": "Feeding: bad",
    "Milking_day_3": "Milking.day = 3", "Parity_ge4": "Parity ≥ 4",
    "Cattle_farm_ge300": "Cattle.farm ≥ 300",
    **{v: v.replace("Path_", "Pathogen: ").replace("_", " ") for v in PATHOGEN_LABELS.values()},
}


def load_raw(sheet):
    """Read a sheet exactly as stored (first unnamed column = record ID)."""
    df = pd.read_excel(DATA_FILE, sheet_name=sheet)
    return df.rename(columns={df.columns[0]: "ID"})


def clean(df_raw):
    """Strip whitespace + lower-case all text columns; rename to clean names."""
    df = df_raw.rename(columns=RAW_TO_CLEAN).copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip().str.lower()
    return df


def load_task(task_key):
    """Cleaned dataframe of one task with binary target column `y`."""
    t = TASKS[task_key]
    df = clean(load_raw(t["sheet"]))
    assert set(df["Status"]) == {t["negative"], t["positive"]}, set(df["Status"])
    df["y"] = (df["Status"] == t["positive"]).astype(int)
    return df


def load_master():
    """Union of the three in-scope sheets, one row per animal ID (3-level Status)."""
    frames = [clean(load_raw(t["sheet"]))[["ID"] + SHARED_VARS + ["Status"]] for t in TASKS.values()]
    m = pd.concat(frames).drop_duplicates("ID").sort_values("ID").reset_index(drop=True)
    return m


def encode(df, with_pathogens=False):
    """Deterministic 0/1 coding per CODEBOOK (+ optional pathogen indicators)."""
    X = pd.DataFrame(index=df.index)
    for feat, (var, level) in CODEBOOK.items():
        X[feat] = (df[var] == level).astype(int)
    if with_pathogens:
        for raw, lab in PATHOGEN_LABELS.items():
            X[lab] = df[raw].astype(int)
    return X


def task_xy(task_key, with_pathogens=False):
    df = load_task(task_key)
    X = encode(df, with_pathogens=with_pathogens)
    y = df["y"].to_numpy()
    return X, y, df
