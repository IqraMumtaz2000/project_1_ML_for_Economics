"""End-to-end pipeline. Run from the project root: python3 run_pipeline.py"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import dgp, etl, models

OUT = "output"
DATA = "data"
os.makedirs(OUT, exist_ok=True)
os.makedirs(DATA, exist_ok=True)

t0 = time.time()

# ----------------------------------------------------------------- data
print("[1/7] generating MEPS-calibrated data ...")
df, truth = dgp.generate(n=25_000)
etl.validate(df)
etl.build_database(df, f"{DATA}/meps_synth.db")
panel = etl.analytical_dataset(f"{DATA}/meps_synth.db")
panel.to_csv(f"{DATA}/analytical_dataset.csv", index=False)
etl.export_star_schema(panel, f"{OUT}/power_bi_export")
with open(f"{OUT}/ground_truth.json", "w") as f:
    json.dump(truth, f, indent=2)
print("      truth:", {k: round(v) for k, v in truth.items()})

X = etl.feature_matrix(panel)
y = panel["TOTEXP22"]
d = panel["DIABDX_M18"]

# --------------------------------------------------------- descriptives
print("[2/7] descriptives ...")
desc_rows = []
for label, sub in [("All adults", panel),
                   ("Diabetes", panel[d == 1]),
                   ("No diabetes", panel[d == 0])]:
    desc_rows.append({
        "group": label,
        "n": len(sub),
        "mean_exp": sub["TOTEXP22"].mean(),
        "median_exp": sub["TOTEXP22"].median(),
        "zero_share": (sub["TOTEXP22"] == 0).mean(),
        "mean_age": sub["AGE22X"].mean(),
        "mean_comorb": sub["COMORB_K"].mean(),
        "fair_poor_health": (sub["RTHLTH53"] >= 4).mean(),
        "uninsured": (sub["INSCOV22"] == 3).mean(),
        "poor_nearpoor": (sub["POVCAT22"] <= 2).mean(),
    })
pd.DataFrame(desc_rows).to_csv(f"{OUT}/table1_descriptives.csv", index=False)

calib = pd.DataFrame([
    ("Diagnosed diabetes prevalence", 0.115, d.mean()),
    ("Zero-expenditure share", 0.14, (y == 0).mean()),
    ("Mean annual expenditure ($)", 8500, y.mean()),
    ("Median annual expenditure ($)", 2100, y.median()),
    ("Top 5% spending share", 0.50, np.sort(y)[-len(y) // 20:].sum() / y.sum()),
    ("Unadjusted diabetes gap ($)", 13000, y[d == 1].mean() - y[d == 0].mean()),
], columns=["moment", "published_target", "synthetic_value"])
calib.to_csv(f"{OUT}/table2_calibration.csv", index=False)

# ----------------------------------------------------------- prediction
print("[3/7] prediction benchmark ...")
pred_tab, fitted, splits = models.prediction_benchmark(X, y, d)
pred_tab.to_csv(f"{OUT}/table3_prediction.csv", index=False)
print(pred_tab.to_string(index=False))

# ------------------------------------------------------------- causal
print("[4/7] causal estimators ...")
rows = []
est, se = models.naive_gap(y, d)
rows.append(("Naive difference in means", est, se))
est, se = models.ols_adjusted(X, y, d)
rows.append(("OLS with linear controls", est, se))
est, se = models.glm_log_link(X, y, d)
rows.append(("GLM log link (AME)", est, se))
est, se = models.ipw(X, y, d)
rows.append(("IPW (LightGBM propensity)", est, se))
est, se = models.dml_plr(X, y, d)
rows.append(("DML partially linear (PLR)", est, se))
est, se = models.dml_irm(X, y, d)
rows.append(("DML interactive (IRM/AIPW)", est, se))

print("      causal forest ...")
cf, cate, cate_lb, cate_ub, cf_ate, cf_se = models.causal_forest(X, y, d)
rows.append(("Causal forest (ATE of CATEs)", cf_ate, cf_se))

causal_tab = pd.DataFrame(rows, columns=["estimator", "estimate", "se"])
causal_tab["true_ATE"] = truth["ATE"]
causal_tab["bias"] = causal_tab["estimate"] - truth["ATE"]
causal_tab["bias_pct_of_truth"] = 100 * causal_tab["bias"] / truth["ATE"]
causal_tab.to_csv(f"{OUT}/table4_causal_estimates.csv", index=False)
print(causal_tab.to_string(index=False))

np.save(f"{DATA}/cate_hat.npy", cate)
np.save(f"{DATA}/cate_lb.npy", cate_lb)
np.save(f"{DATA}/cate_ub.npy", cate_ub)
panel_truth = df.set_index("DUPERSID").loc[panel["DUPERSID"], "_theta_true"]
np.save(f"{DATA}/cate_true.npy", panel_truth.values)

# CATE alignment diagnostics
corr = float(np.corrcoef(cate, panel_truth.values)[0, 1])
grp = pd.DataFrame({"age": panel["AGE22X"], "true": panel_truth.values,
                    "hat": cate})
grp["age_band"] = pd.cut(grp["age"], [17, 34, 44, 54, 64, 74, 85])
band = grp.groupby("age_band", observed=True)[["true", "hat"]].mean()
band.to_csv(f"{OUT}/table5_cate_by_age.csv")
with open(f"{OUT}/cate_alignment.json", "w") as f:
    json.dump({"corr_true_vs_cf": corr,
               "att_true": truth["ATT"],
               "att_cf": float(cate[d.values == 1].mean())}, f, indent=2)
print(f"      corr(true CATE, CF CATE) = {corr:.3f}")

# ----------------------------------------------------------------- shap
print("[5/7] SHAP on the LightGBM outcome model ...")
import shap
Xtr, Xte, ytr, yte = splits
explainer = shap.TreeExplainer(fitted["LightGBM"])
sample = Xte.sample(2500, random_state=1)
shap_values = explainer.shap_values(sample)
np.save(f"{DATA}/shap_values.npy", shap_values)
sample.to_csv(f"{DATA}/shap_sample.csv", index=False)

# ---------------------------------------------------------- monte carlo
print("[6/7] Monte Carlo benchmark (30 reps x n=8000) ...")
mc, mc_summary = models.monte_carlo(dgp.generate, n_reps=30, n=8000)
mc.to_csv(f"{OUT}/mc_draws.csv", index=False)
mc_summary.to_csv(f"{OUT}/table6_mc_summary.csv", index=False)
print(mc_summary.to_string(index=False))

print(f"[7/7] done in {time.time() - t0:,.0f}s")
