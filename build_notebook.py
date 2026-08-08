"""Builds analysis_notebook.ipynb: code and interpretation aligned step by step."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

# ----------------------------------------------------------------------
md("""# Estimating the causal effect of diabetes on healthcare expenditure with double machine learning

## A MEPS-calibrated ground-truth benchmark

This notebook walks through the full project in twelve steps. Each step pairs the code with a short interpretation written for readers who know basic econometrics but may be new to causal machine learning.

**The core idea.** With observational survey data we can never check whether a causal estimate is right, because the truth is unobserved. Here we build a synthetic population of 25,000 U.S. adults calibrated to published moments of the Medical Expenditure Panel Survey (MEPS) and the American Diabetes Association cost study. The treatment assignment model and the individual treatment effect are known exactly, so the bias of every estimator becomes a number we can report rather than a claim we have to defend. Variable names follow the real AHRQ Full Year Consolidated file (TOTEXP22, DIABDX_M18, AGE22X and so on), so the identical pipeline runs on real MEPS data once downloaded.

**Menu of estimators.** Naive difference in means, OLS with controls, a log-link GLM, inverse probability weighting, double machine learning in both its partially linear (PLR) and interactive (IRM) forms, and a causal forest for effect heterogeneity, followed by SHAP for model interpretation and a 30-replication Monte Carlo study.""")

# Step 0
md("""## Step 0. Setup and reproducibility

All randomness flows from one seed. The `src` package holds the data generating process (`dgp.py`), the ETL and validation layer (`etl.py`), and the estimator suite (`models.py`). Package versions are printed so the environment can be recreated.""")
code("""import numpy as np, pandas as pd, matplotlib.pyplot as plt
import sqlite3, warnings, sklearn, doubleml, econml, lightgbm, xgboost, shap
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})

from src.dgp import generate, RNG_SEED
from src import models
from src.etl import validate, build_database, analytical_dataset, \\
                    feature_matrix, export_star_schema

print("seed:", RNG_SEED)
for m in (np, pd, sklearn, doubleml, econml, lightgbm, xgboost, shap):
    print(f"{m.__name__:12s} {m.__version__}")""")

# Step 1
md("""## Step 1. Generate the calibrated population and record the truth

The structural model has three parts. Treatment (diagnosed diabetes) follows a logistic model in age, body mass index, comorbidity count, self-rated health, poverty category and race. Untreated expenditure follows a two-part model, a logistic gate for any use at all and a lognormal amount with heteroskedastic errors, which is the standard shape of health spending data. The individual treatment effect is

$$\\theta(X) = 3600 + 80\\,\\max(\\text{age}-40,0) + 1200\\,\\text{comorbidities} + 2000\\,\\mathbf{1}\\{\\text{fair or poor health}\\}$$

so the effect rises with age and clinical complexity, the pattern the cost-of-illness literature reports for diabetes. Because we wrote $\\theta(X)$ down, the average treatment effect (ATE) and the effect on the treated (ATT) are exact numbers, not estimates.""")
code("""df, truth = generate(n=25_000, seed=RNG_SEED)

print(f"n = {len(df):,}")
print(f"True ATE (average over everyone)  : ${truth['ATE']:>9,.0f}")
print(f"True ATT (average over diabetics) : ${truth['ATT']:>9,.0f}")
print(f"Expected naive gap in this draw   : ${truth['naive_gap_expected']:>9,.0f}")
df[["AGE22X", "BMINDX53", "COMORB_K", "RTHLTH53",
    "DIABDX_M18", "TOTEXP22"]].head()""")
md("""The ATT ($8,730) is fifty percent larger than the ATE ($5,834). That gap is not a nuisance, it is the point: the same people whose diabetes costs the most are also the most likely to have diabetes, because both run through age, weight and comorbidity. The naive comparison of means in this draw is around $14,900, more than two and a half times the ATE, before any estimator has touched the data. Keep these three numbers in mind; the rest of the notebook measures how close each method gets to them.""")

# Step 2
md("""## Step 2. Validation and a relational ETL layer

Real projects do not read one flat file. We run the simulated survey through a validation gate (range checks, coding checks, top-code check), load it into a normalized SQLite schema (patients, conditions, insurance, socioeconomic status, expenditure), and rebuild the analytical dataset with a SQL join. The truth columns live in a separate oracle table that no estimator is allowed to read.""")
code("""validate(df)
db_path = "data/meps_synth.db"
build_database(df, db_path)
adf = analytical_dataset(db_path)

con = sqlite3.connect(db_path)
tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", con)
con.close()
print("tables:", ", ".join(tables["name"]))
print("analytical dataset:", adf.shape)
export_star_schema(df, "output/power_bi_export")
print("star schema for Power BI written to output/power_bi_export/")""")

# Step 3
md("""## Step 3. Descriptive statistics

Two habits from applied health economics: always look at the raw distribution before modeling it, and always tabulate treated against untreated before adjusting anything.""")
code("""y, d = df["TOTEXP22"], df["DIABDX_M18"]

def block(s):
    return pd.Series({"n": len(s), "mean": s.mean(),
                      "median": s.median(),
                      "share zero": (s == 0).mean(),
                      "p95": s.quantile(0.95)})

desc = pd.DataFrame({"No diabetes": block(y[d == 0]),
                     "Diabetes":    block(y[d == 1]),
                     "All":         block(y)}).T
grp = df.groupby("DIABDX_M18")
extra = pd.DataFrame({
    "mean age":       grp["AGE22X"].mean(),
    "mean comorb":    grp["COMORB_K"].mean(),
    "fair/poor health": grp["RTHLTH53"].apply(lambda s: (s >= 4).mean()),
    "uninsured":      grp["INSCOV22"].apply(lambda s: (s == 3).mean()),
}).rename(index={0: "No diabetes", 1: "Diabetes"})
display(desc.round(2)); display(extra.round(3))""")
code("""fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(np.minimum(y, 60_000), bins=80, color="#4878a8")
ax[0].axvline(y.mean(), color="crimson", ls="--", label=f"mean ${y.mean():,.0f}")
ax[0].axvline(y.median(), color="seagreen", ls="--", label=f"median ${y.median():,.0f}")
ax[0].set(title="Annual expenditure (top-coded at $60k for display)",
          xlabel="dollars", ylabel="persons"); ax[0].legend()
pos = y[y > 0]
dpos = d[y > 0]
for k, lab, c in [(0, "No diabetes", "#4878a8"), (1, "Diabetes", "#d08050")]:
    ax[1].hist(np.log10(pos[dpos == k]), bins=60, density=True,
               alpha=0.6, label=lab, color=c)
ax[1].set(title="Positive spending, log10 scale", xlabel="log10 dollars",
          ylabel="density"); ax[1].legend()
plt.tight_layout(); plt.show()""")
md("""The distribution behaves like real MEPS: about 14 percent of adults spend nothing, the median sits near $2,200 while the mean is close to $8,200, and a heavy right tail drives that wedge. Diabetics spend $21,443 on average against $6,508 for everyone else, but they are also 21 years older, carry 1.2 more chronic conditions, and report fair or poor health four and a half times as often. The unadjusted gap is confounded by construction, which is what makes it a fair test.""")

# Step 4
md("""## Step 4. Calibration against published targets

A synthetic benchmark is only informative if it lives where real data lives. Six moments are checked against published MEPS 2022 and ADA figures.""")
code("""targets = pd.DataFrame([
    ("Diabetes prevalence (diagnosed, adults)", 0.115, d.mean()),
    ("Share with zero expenditure",             0.14, (y == 0).mean()),
    ("Mean annual expenditure",                 8500,  y.mean()),
    ("Median annual expenditure",               2100,  y.median()),
    ("Top 5% share of total spending",          0.50,
     y.sort_values().iloc[-int(0.05 * len(y)):].sum() / y.sum()),
    ("Unadjusted diabetic vs non-diabetic gap", 13000,
     y[d == 1].mean() - y[d == 0].mean()),
], columns=["moment", "published target", "synthetic value"])
targets["synthetic value"] = targets["synthetic value"].round(3)
targets""")
md("""Every moment lands on or near its target. The largest miss is the top 5 percent concentration (0.45 against roughly 0.50); pushing the tail further would have destabilized the treatment effect calibration, and 45 percent concentration is already hostile enough to punish estimators that assume homoskedastic errors.""")

# Step 5
md("""## Step 5. Prediction benchmark: can machine learning even predict spending?

Before asking ML to help with causal inference, it is worth asking whether it predicts this outcome better than OLS. We fit OLS, a random forest, XGBoost and LightGBM on a 75/25 split and score the held-out quarter on the dollar scale and, as a supplement, on log(1+y).""")
code("""X = feature_matrix(df)
pred_tab, fitted, (Xtr, Xte, ytr, yte) = models.prediction_benchmark(X, y, d)

# Supplement: the same model classes retrained on log(1+y), scored on the
# log scale, which is the metric most spending papers report.
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

Xd = X.copy(); Xd["diabetes"] = d.values
ylog = np.log1p(y)
Xtr_l, Xte_l, ytr_l, yte_l = train_test_split(Xd, ylog, test_size=0.25,
                                              random_state=20260806)
log_specs = {
    "OLS": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300,
        min_samples_leaf=20, n_jobs=-1, random_state=1),
    "XGBoost": XGBRegressor(n_estimators=500, learning_rate=0.05,
        max_depth=5, subsample=0.8, colsample_bytree=0.8,
        random_state=1, n_jobs=-1),
    "LightGBM": LGBMRegressor(n_estimators=400, learning_rate=0.05,
        num_leaves=31, min_child_samples=40, random_state=1, verbose=-1),
}
log_r2 = {}
for name, mod in log_specs.items():
    mod.fit(Xtr_l, ytr_l)
    log_r2[name] = r2_score(yte_l, mod.predict(Xte_l))
pred_tab["test_R2_log"] = pred_tab["model"].map(log_r2)
pred_tab.round(3)""")
md("""The honest answer is no. OLS reaches R-squared 0.080 in dollars and 0.199 in logs; no learner beats it on either scale, and the boosted models trail badly in dollars because squared-error boosting chases the heavy tail. Two lessons follow. First, single-digit R-squared is normal for individual health spending, where most variance is idiosyncratic shocks no covariate captures. Second, whatever double machine learning gains in the next steps, it cannot gain it by predicting better. That distinction matters for how we explain DML to applied audiences.""")

# Step 6
md("""## Step 6. Naive gap and OLS with controls

The first two rungs of the causal ladder. OLS regresses expenditure on the diabetes indicator plus the full covariate set, with heteroskedasticity-robust (HC1) standard errors.""")
code("""rows = []
est, se = models.naive_gap(y, d)
rows.append(("Naive difference in means", est, se))
est, se = models.ols_adjusted(X, y, d)
rows.append(("OLS with controls", est, se))
tab = pd.DataFrame(rows, columns=["estimator", "estimate", "SE"])
tab["bias vs ATE"] = tab["estimate"] - truth["ATE"]
tab["bias %"] = (100 * tab["bias vs ATE"] / truth["ATE"]).round(1)
tab.round(1)""")
md("""The naive gap of $14,934 overstates the ATE by 156 percent. About $2,900 of that excess is compositional, the mechanical result of the ATT exceeding the ATE when effects rise with age and the treated are old; the rest is selection on the untreated outcome. OLS cuts the bias by roughly two thirds but still lands 56 percent high at $9,112. Its residual error has two separable sources: the baseline expenditure function is log-linear with interactions, which a linear-in-levels regression misspecifies, and under heterogeneous effects OLS estimates a variance-weighted average that tilts toward covariate cells with propensity near one half (Angrist 1998; Sloczynski 2022), which here are the older, sicker, high-effect cells.""")

# Step 7
md("""## Step 7. Log-link GLM and inverse probability weighting

Two classical repairs. The GLM with a log link fixes the functional form of the outcome; the estimate reported is the average marginal dollar effect of switching diabetes on. IPW comes from the other side: it models treatment instead of the outcome, with a cross-fitted LightGBM propensity score, trimming at 0.01, and normalized weights.""")
code("""est, se = models.glm_log_link(X, y, d)
rows.append(("GLM log link (AME)", est, se))
est, se = models.ipw(X, y, d)
rows.append(("IPW (LightGBM propensity)", est, se))
tab = pd.DataFrame(rows, columns=["estimator", "estimate", "SE"])
tab["bias vs ATE"] = tab["estimate"] - truth["ATE"]
tab["bias %"] = (100 * tab["bias vs ATE"] / truth["ATE"]).round(1)
tab.round(1)""")
md("""Both single-model repairs land within 15 percent of the truth, the GLM at $4,982 (15 percent low) and IPW at $5,190 (11 percent low). Each depends entirely on getting its one model right, and each undershoots here for its own reason: the GLM restricts effect heterogeneity through its link, while IPW is noisy where propensities are extreme. The pattern motivates doubly robust methods, which need only one of the two models to be right and, in the DML version, remain valid when both are estimated by regularized learners.""")

# Step 8
md("""## Step 8. Double machine learning, PLR and IRM

Both DML estimators use LightGBM for the nuisance functions with 3-fold cross-fitting. The partially linear model (PLR) assumes a constant effect $\\theta$; the interactive model (IRM) is the AIPW, doubly robust score, allowing full effect heterogeneity, with propensity trimming at 0.01.""")
code("""est, se = models.dml_plr(X, y, d)
rows.append(("DML PLR", est, se))
est, se = models.dml_irm(X, y, d)
rows.append(("DML IRM (AIPW)", est, se))
tab = pd.DataFrame(rows, columns=["estimator", "estimate", "SE"])
tab["bias vs ATE"] = tab["estimate"] - truth["ATE"]
tab["bias %"] = (100 * tab["bias vs ATE"] / truth["ATE"]).round(1)
tab.round(1)""")
md("""This is the most instructive contrast in the project. IRM lands at $5,875, less than one percent from the ATE of $5,834. PLR lands at $7,566, thirty percent above it, and nothing went wrong computationally. PLR is derived under a constant effect; when effects vary it converges to an overlap-weighted average of the individual effects, which sits between the ATE ($5,834) and the ATT ($8,730), and $7,566 falls right in that band. The applied lesson is blunt. A researcher who reports a PLR coefficient as the average treatment effect of a chronic condition can be off by nearly a third with no identification failure at all. Choosing the estimand matters as much as choosing the estimator.""")

# Step 9
md("""## Step 9. Causal forest: who is affected, and by how much?

The causal forest (econml's `CausalForestDML`, 600 trees, LightGBM nuisances) estimates the conditional effect $\\theta(X)$ for every person. Because our population carries its true $\\theta(X)$, we can score the forest at the individual level, a check no real dataset permits.""")
code("""cf, cate_hat, lb, ub, cf_ate, cf_ate_se = models.causal_forest(X, y, d)
cate_true = df["_theta_true"].values

corr = np.corrcoef(cate_true, cate_hat)[0, 1]
att_hat = cate_hat[d == 1].mean()
print(f"Mean estimated CATE : ${cf_ate:>8,.0f}  (SE ${cf_ate_se:,.0f})")
print(f"True ATE            : ${truth['ATE']:>8,.0f}")
print(f"Corr(true, estimated person-level CATE): {corr:.3f}")
print(f"Implied ATT ${att_hat:,.0f}  vs true ATT ${truth['ATT']:,.0f}")""")
code("""bands = pd.cut(df["AGE22X"], [17, 34, 49, 64, 85],
               labels=["18-34", "35-49", "50-64", "65+"])
by_age = pd.DataFrame({"age band": bands,
                       "true": cate_true, "estimated": cate_hat}) \\
           .groupby("age band", observed=True).mean()
axp = by_age.plot(kind="bar", figsize=(8, 4), color=["#4878a8", "#d08050"],
                  rot=0,
                  title="Treatment effect by age band: truth vs causal forest")
axp.set_ylabel("dollars per year")
plt.tight_layout(); plt.show()
by_age.round(0)""")
md("""The forest recovers the mean effect ($6,189, six percent high) and, more valuably, the shape of heterogeneity: the correlation with the true person-level effect is 0.79, and the age gradient tracks the truth in every band. Its implied ATT of $8,628 sits 1.2 percent from the true $8,730. The wide standard error on the mean (about $2,267) is characteristic of forests and is the price paid for person-level detail; when only the average is wanted, IRM is the sharper tool.""")

# Step 10
md("""## Step 10. SHAP: what drives predicted spending

SHAP values decompose the LightGBM prediction of expenditure into per-person feature contributions. One caution belongs in every applied write-up: SHAP explains the prediction model, not the causal structure. A feature can carry large SHAP values purely by proxying for confounders.""")
code("""expl = shap.TreeExplainer(fitted["LightGBM"])
idx = np.random.default_rng(RNG_SEED).choice(len(Xte), 2000, replace=False)
Xs = Xte.iloc[idx]
sv = expl.shap_values(Xs)
shap.summary_plot(sv, Xs, max_display=12, show=False)
plt.tight_layout(); plt.show()""")
md("""Age, comorbidity count, self-rated health and the diabetes indicator dominate, matching the structure we built in. The reading is consistent with the causal results but not a substitute for them: SHAP ranks predictive contributions, and the causal forest is what turns the diabetes indicator's contribution into a dollar-denominated treatment effect with a confidence interval.""")

# Step 11
md("""## Step 11. Monte Carlo: 30 replications

A single draw can flatter any estimator. We redraw the population 30 times at n = 8,000 with fresh seeds and score the naive gap, OLS, PLR and IRM against each draw's true ATE on bias, RMSE and 95 percent confidence interval coverage. This cell takes a few minutes.""")
code("""mc, mc_summary = models.monte_carlo(generate, n_reps=30, n=8000,
                                    base_seed=7000)
order = ["Naive difference", "OLS with controls", "DML PLR", "DML IRM"]
mc_summary = mc_summary.set_index("estimator").loc[order].reset_index()
mc_summary.round(1)""")
code("""fig, ax = plt.subplots(figsize=(9, 4.5))
data = [mc.loc[mc.estimator == e, "bias"] for e in order]
bp = ax.boxplot(data, labels=order, patch_artist=True)
for p in bp["boxes"]:
    p.set_facecolor("#9db8d2")
ax.axhline(0, color="crimson", ls="--", lw=1)
ax.set(title="Bias against the true ATE across 30 Monte Carlo draws",
       ylabel="bias, dollars")
plt.tight_layout(); plt.show()""")
md("""The single-draw story survives replication. The naive gap averages about $8,900 of bias and its confidence interval never covers the truth. OLS keeps roughly $3,200 of systematic bias with 20 percent coverage, so its intervals are precise about the wrong number. PLR's 70 percent coverage is the estimand mismatch made visible. IRM behaves best on every criterion: mean bias near minus $420, the lowest RMSE at about $2,200, and 90 percent coverage against a nominal 95, with the small shortfall reflecting how hard heavy tails make variance estimation at n = 8,000.""")

# Step 12
md("""## Step 12. Conclusions, and running this on real MEPS

**What the benchmark establishes.** On expenditure data with realistic zero mass, tail concentration, heteroskedasticity and nonlinear confounding, the doubly robust DML estimator (IRM) recovers the truth to within one percent and the causal forest to within seven, while every conventional alternative misses by 11 to 156 percent, and only IRM comes close to honest confidence intervals. The gains do not come from predictive power, which OLS matches, but from orthogonalization and from targeting the right estimand.

**What it does not establish.** Nothing here proves diabetes causes a $5,834 expenditure increase in the United States. On real MEPS the same assumptions, above all no unmeasured confounding, carry the full inferential weight, and no estimator can rescue them if they fail.

**To run on real data.** Download the MEPS HC-243 Full Year Consolidated file from meps.ahrq.gov, keep adults with valid DIABDX_M18, and point the pipeline at it; column names already match. Two changes are then required: apply the survey weight PERWT22F with design-based variance estimation (VARSTR, VARPSU), and drop every step that reads the truth oracle, since real data has no `_theta_true`. The Monte Carlo harness stays useful as a placebo laboratory: estimators that misbehave here deserve extra suspicion there.

**Files this notebook regenerates.** The SQLite database (`data/meps_synth.db`), the Power BI star schema (`output/power_bi_export/`), and all in-line tables and figures. The Power BI guide (`POWERBI_GUIDE.md`) explains how to turn the star schema into a working dashboard.""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "language": "python",
                                "display_name": "Python 3"}
nbf.write(nb, "analysis_notebook.ipynb")
print("notebook written:", len(C), "cells")
