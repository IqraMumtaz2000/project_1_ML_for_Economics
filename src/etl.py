"""
ETL: person-level records -> relational store -> analytical dataset.

The relational layout mirrors how the real MEPS Household Component
splits information across the Full Year Consolidated file, the Medical
Conditions file, and event files. Running the pipeline against real
MEPS only requires pointing `load_raw` at the HC-243 extract; column
names already follow the FYC PUF conventions.

Tables
------
patients      DUPERSID, AGE22X, SEX, RACETHX, REGION22, EDUCYR,
              MARRY22X, EMPST, BMINDX53, RTHLTH53
conditions    DUPERSID, DIABDX_M18, COMORB_K
insurance     DUPERSID, INSCOV22
ses           DUPERSID, POVCAT22
expenditure   DUPERSID, TOTEXP22
truth         DUPERSID, m_x, theta_true, y0     (oracle table, synthetic only)
"""

import sqlite3

import numpy as np
import pandas as pd

REQUIRED_COLS = [
    "DUPERSID", "AGE22X", "SEX", "RACETHX", "REGION22", "EDUCYR",
    "MARRY22X", "EMPST", "BMINDX53", "RTHLTH53", "DIABDX_M18",
    "COMORB_K", "INSCOV22", "POVCAT22", "TOTEXP22",
]


def validate(df):
    """Basic integrity checks before anything touches a model."""
    problems = []
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
    if df["DUPERSID"].duplicated().any():
        problems.append("duplicate person identifiers")
    if (df["TOTEXP22"] < 0).any():
        problems.append("negative expenditures")
    if not df["DIABDX_M18"].isin([0, 1]).all():
        problems.append("treatment not binary")
    if df[REQUIRED_COLS].isna().any().any():
        problems.append("missing values in analytical columns")
    if not df["AGE22X"].between(18, 85).all():
        problems.append("age outside adult range")
    if problems:
        raise ValueError("; ".join(problems))
    return True


def build_database(df, db_path):
    """Normalize the flat file into a small relational schema."""
    con = sqlite3.connect(db_path)
    df[["DUPERSID", "AGE22X", "SEX", "RACETHX", "REGION22", "EDUCYR",
        "MARRY22X", "EMPST", "BMINDX53", "RTHLTH53"]].to_sql(
        "patients", con, if_exists="replace", index=False)
    df[["DUPERSID", "DIABDX_M18", "COMORB_K"]].to_sql(
        "conditions", con, if_exists="replace", index=False)
    df[["DUPERSID", "INSCOV22"]].to_sql(
        "insurance", con, if_exists="replace", index=False)
    df[["DUPERSID", "POVCAT22"]].to_sql(
        "ses", con, if_exists="replace", index=False)
    df[["DUPERSID", "TOTEXP22"]].to_sql(
        "expenditure", con, if_exists="replace", index=False)
    if "_theta_true" in df.columns:
        oracle = df[["DUPERSID", "_m_x", "_theta_true", "_Y0"]].rename(
            columns={"_m_x": "m_x", "_theta_true": "theta_true", "_Y0": "y0"})
        oracle.to_sql("truth", con, if_exists="replace", index=False)
    con.commit()
    con.close()


ANALYTICAL_SQL = """
SELECT p.DUPERSID, p.AGE22X, p.SEX, p.RACETHX, p.REGION22, p.EDUCYR,
       p.MARRY22X, p.EMPST, p.BMINDX53, p.RTHLTH53,
       c.DIABDX_M18, c.COMORB_K,
       i.INSCOV22, s.POVCAT22, e.TOTEXP22
FROM patients p
JOIN conditions  c ON c.DUPERSID = p.DUPERSID
JOIN insurance   i ON i.DUPERSID = p.DUPERSID
JOIN ses         s ON s.DUPERSID = p.DUPERSID
JOIN expenditure e ON e.DUPERSID = p.DUPERSID
"""


def analytical_dataset(db_path):
    con = sqlite3.connect(db_path)
    out = pd.read_sql(ANALYTICAL_SQL, con)
    con.close()
    return out


def feature_matrix(df):
    """Design matrix for the ML and causal ML estimators.

    Categorical variables are one-hot encoded; continuous variables stay
    on their natural scale. Tree learners do not need more than this,
    which is part of the argument for them.
    """
    X = pd.DataFrame(index=df.index)
    X["age"] = df["AGE22X"]
    X["female"] = (df["SEX"] == 2).astype(int)
    X["educyr"] = df["EDUCYR"]
    X["bmi"] = df["BMINDX53"]
    X["comorb"] = df["COMORB_K"]
    X["srh"] = df["RTHLTH53"]
    X["employed"] = df["EMPST"]
    X["married"] = df["MARRY22X"]
    for k in [1, 3, 4, 5]:
        X[f"race_{k}"] = (df["RACETHX"] == k).astype(int)
    for k in [2, 3, 4]:
        X[f"region_{k}"] = (df["REGION22"] == k).astype(int)
    for k in [2, 3, 4, 5]:
        X[f"pov_{k}"] = (df["POVCAT22"] == k).astype(int)
    for k in [2, 3]:
        X[f"ins_{k}"] = (df["INSCOV22"] == k).astype(int)
    return X


def export_star_schema(df, out_dir):
    """CSV export laid out for a Power BI model: one fact table plus
    dimension lookups, so measures and slicers come for free."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    fact = df[["DUPERSID", "TOTEXP22", "DIABDX_M18", "COMORB_K",
               "AGE22X", "POVCAT22", "INSCOV22", "RTHLTH53"]].copy()
    fact["age_band"] = pd.cut(
        df["AGE22X"], [17, 34, 49, 64, 85],
        labels=["18-34", "35-49", "50-64", "65+"])
    fact.to_csv(f"{out_dir}/fact_expenditure.csv", index=False)
    pd.DataFrame({"POVCAT22": [1, 2, 3, 4, 5],
                  "poverty_label": ["Poor", "Near poor", "Low income",
                                    "Middle income", "High income"]}
                 ).to_csv(f"{out_dir}/dim_poverty.csv", index=False)
    pd.DataFrame({"INSCOV22": [1, 2, 3],
                  "insurance_label": ["Any private", "Public only",
                                      "Uninsured"]}
                 ).to_csv(f"{out_dir}/dim_insurance.csv", index=False)
    pd.DataFrame({"RTHLTH53": [1, 2, 3, 4, 5],
                  "health_label": ["Excellent", "Very good", "Good",
                                   "Fair", "Poor"]}
                 ).to_csv(f"{out_dir}/dim_health.csv", index=False)
