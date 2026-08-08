"""
MEPS-calibrated data generating process (DGP) with known ground truth.

Generates person-level records that mimic the MEPS Full Year Consolidated
public use file (variable names follow AHRQ FYC PUF conventions, 2022
vintage: TOTEXP22, DIABDX_M18, AGE22X, POVCAT22, INSCOV22, ...) so that
the downstream ETL and estimation pipeline runs unchanged on the real
HC-243 file.

Calibration targets (population moments the DGP is tuned to reproduce)
come from published AHRQ MEPS statistical briefs and tables for the
adult civilian noninstitutionalized population, and from the American
Diabetes Association's economic burden estimates:

  - diagnosed diabetes prevalence among adults        ~ 0.115
  - share of adults with zero annual expenditure      ~ 0.14
  - mean total annual expenditure (adults)            ~ $8,500
  - median total annual expenditure (adults)          ~ $2,100
  - unadjusted expenditure gap, diabetes vs not       ~ $12,500
  - top 5% of spenders' share of total spending       ~ 0.50

The scientific point of the exercise: because the treatment assignment
model m(X) and the outcome model g(X) + theta(X) * D are known exactly,
every estimator's bias can be measured rather than argued about.

Structural model
----------------
    D  ~ Bernoulli( m(X) )                       (selection on observables)
    Y0 = S * exp( g(X) + sigma(X) * eps )        (two-part, semicontinuous)
    Y1 = Y0 + theta(X)                           (additive dollar effect)
    Y  = D * Y1 + (1 - D) * Y0

with S a Bernoulli utilization indicator, so Y has a genuine mass at
zero, a heavy right tail, heteroskedastic errors, and confounding
through age, body mass, comorbidity, self-rated health and income.
"""

import numpy as np
import pandas as pd

RNG_SEED = 20260806


def _softclip(x, lo, hi):
    return np.clip(x, lo, hi)


def true_theta(df):
    """Ground-truth conditional average treatment effect theta(X), in dollars.

    Rises with age past 40, with comorbidity count, and with poor
    self-rated health. This is the quantity the causal forest is asked
    to recover.
    """
    age_part = 80.0 * np.maximum(df["AGE22X"] - 40, 0)
    comorb_part = 1200.0 * df["COMORB_K"]
    health_part = 2000.0 * (df["RTHLTH53"] >= 4).astype(float)
    return 3600.0 + age_part + comorb_part + health_part


def generate(n=25_000, seed=RNG_SEED):
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Demographics
    # ------------------------------------------------------------------
    # Adult age distribution, roughly matching the ACS/MEPS adult profile
    age = rng.choice(
        np.arange(18, 86),
        size=n,
        p=_age_weights(),
    ).astype(float)

    sex = rng.integers(1, 3, size=n)  # 1 male, 2 female (MEPS coding)

    # RACETHX: 1 Hispanic, 2 NH White, 3 NH Black, 4 NH Asian, 5 NH Other
    racethx = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.17, 0.60, 0.12, 0.06, 0.05])

    region = rng.choice([1, 2, 3, 4], size=n, p=[0.17, 0.21, 0.38, 0.24])

    educ = _softclip(rng.normal(13.4, 2.9, n).round(), 0, 17)

    # Poverty category depends weakly on education and age (retirees)
    pov_score = (
        0.32 * (educ - 13)
        - 0.012 * np.abs(age - 50)
        + rng.normal(0, 1.35, n)
    )
    povcat = np.digitize(pov_score, np.quantile(pov_score, [0.09, 0.145, 0.29, 0.60]))
    povcat = povcat + 1  # 1 poor ... 5 high income (MEPS POVCAT coding)

    # Insurance: private / public only / uninsured, driven by age + poverty
    p_priv = 1 / (1 + np.exp(-(-1.1 + 0.55 * povcat + 0.012 * (age < 65) * (age - 40))))
    p_unins = 1 / (1 + np.exp(-(-2.2 - 0.5 * povcat + 2.6 * (age < 65) - 0.15 * (age < 65) * (povcat - 1))))
    u = rng.uniform(size=n)
    inscov = np.where(u < p_unins * 0.35, 3, np.where(rng.uniform(size=n) < p_priv, 1, 2))
    inscov[age >= 65] = np.where(rng.uniform(size=(age >= 65).sum()) < 0.45, 1, 2)  # Medicare era

    employed = ((age < 65) & (rng.uniform(size=n) < 0.72 - 0.04 * (5 - povcat))).astype(int)
    married = (rng.uniform(size=n) < _softclip(0.20 + 0.010 * age, 0, 0.62)).astype(int)

    # Body mass index, mildly increasing with age until 65
    bmi = 27.6 + 0.045 * (np.minimum(age, 65) - 45) + rng.normal(0, 5.1, n)
    bmi = _softclip(bmi, 15, 55)

    # ------------------------------------------------------------------
    # Comorbidity and health status
    # ------------------------------------------------------------------
    lam = np.exp(-2.15 + 0.038 * age + 0.030 * (bmi - 27) - 0.05 * (povcat - 3))
    comorb = rng.poisson(_softclip(lam, 0, 6))
    comorb = _softclip(comorb, 0, 5)

    # Self-rated health 1 excellent ... 5 poor
    h_lat = (
        1.35
        + 0.016 * age
        + 0.38 * comorb
        + 0.028 * (bmi - 27)
        - 0.13 * povcat
        + rng.normal(0, 0.85, n)
    )
    rthlth = _softclip(np.round(h_lat), 1, 5)

    df = pd.DataFrame(
        {
            "DUPERSID": [f"P{seed % 97:02d}{i:07d}" for i in range(n)],
            "AGE22X": age,
            "SEX": sex,
            "RACETHX": racethx,
            "REGION22": region,
            "EDUCYR": educ,
            "POVCAT22": povcat,
            "INSCOV22": inscov,
            "EMPST": employed,
            "MARRY22X": married,
            "BMINDX53": bmi,
            "COMORB_K": comorb,
            "RTHLTH53": rthlth,
        }
    )

    # ------------------------------------------------------------------
    # Treatment: diagnosed diabetes, selection on observables
    # ------------------------------------------------------------------
    lin_m = (
        -5.55
        + 0.052 * age
        + 0.105 * (bmi - 27)
        + 0.0021 * (bmi - 27) ** 2
        + 0.26 * comorb
        + 0.16 * (rthlth - 3)
        - 0.10 * (povcat - 3)
        + 0.30 * np.isin(racethx, [1, 3]).astype(float)
    )
    m_x = 1 / (1 + np.exp(-lin_m))
    m_x = _softclip(m_x, 0.001, 0.985)  # overlap by construction
    D = rng.binomial(1, m_x)

    # ------------------------------------------------------------------
    # Untreated potential outcome Y0: two-part, nonlinear, heteroskedastic
    # ------------------------------------------------------------------
    lin_s = (
        -1.15
        + 0.030 * age
        + 0.45 * (sex == 2)
        + 0.85 * (inscov != 3)
        + 0.55 * comorb
        + 0.18 * rthlth
    )
    p_any = 1 / (1 + np.exp(-lin_s))
    S = rng.binomial(1, p_any)

    a = age
    g_x = (
        7.42
        + 0.012 * (a - 45)
        + 0.00025 * np.maximum(a - 60, 0) ** 2      # convex old-age ramp
        + 0.08 * comorb
        + 0.012 * comorb * (a - 45) / 10            # age x comorbidity interaction
        + 0.07 * (rthlth - 3)
        + 0.015 * (rthlth - 3) ** 2
        + 0.24 * (inscov == 2)
        + 0.13 * (inscov == 1)
        + 0.085 * (povcat - 3) * (inscov == 1)      # income matters mainly if insured
        + 0.13 * (sex == 2)
        + 0.008 * (bmi - 27)
    )
    sigma_x = 1.50 + 0.01 * (rthlth - 3)
    eps = rng.normal(0, 1, n)
    Y0 = S * np.exp(g_x + sigma_x * eps)
    Y0 = np.minimum(Y0, 750_000)  # top-code, as AHRQ effectively does

    theta = true_theta(df)
    Y1 = Y0 + theta
    Y = np.where(D == 1, Y1, Y0)

    df["DIABDX_M18"] = D
    df["TOTEXP22"] = Y.round(2)
    df["_m_x"] = m_x
    df["_theta_true"] = theta
    df["_Y0"] = Y0.round(2)

    truth = {
        "ATE": float(theta.mean()),
        "ATT": float(theta[D == 1].mean()),
        "naive_gap_expected": float(Y[D == 1].mean() - Y[D == 0].mean()),
    }
    return df, truth


def _age_weights():
    ages = np.arange(18, 86)
    w = np.ones_like(ages, dtype=float)
    w[(ages >= 18) & (ages < 35)] = 1.15
    w[(ages >= 35) & (ages < 55)] = 1.05
    w[(ages >= 55) & (ages < 70)] = 0.95
    w[ages >= 70] = 0.62
    return w / w.sum()


if __name__ == "__main__":
    df, truth = generate()
    print(df.describe().T)
    print(truth)
