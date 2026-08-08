"""Publication figures. Run from project root: python3 -m src.figures"""

import json

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "figure.dpi": 150, "font.size": 11, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.labelsize": 11,
    "savefig.bbox": "tight",
})
BLUE, ORANGE, GREEN, RED, PURPLE = (
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3")

OUT = "output"
panel = pd.read_csv("data/analytical_dataset.csv")
truth = json.load(open(f"{OUT}/ground_truth.json"))
y = panel["TOTEXP22"]
d = panel["DIABDX_M18"]


def money(x, _):
    return f"${x/1000:,.0f}k" if abs(x) >= 1000 else f"${x:,.0f}"


# Figure 1: expenditure distribution ---------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.hist(np.minimum(y, 60000), bins=60, color=BLUE, edgecolor="white",
        alpha=0.85)
ax.axvline(y.mean(), color=RED, ls="--", lw=1.5,
           label=f"Mean ${y.mean():,.0f}")
ax.axvline(y.median(), color=GREEN, ls="--", lw=1.5,
           label=f"Median ${y.median():,.0f}")
ax.set_title("Annual expenditure (top-coded at $60k)")
ax.set_xlabel("Total annual expenditure")
ax.set_ylabel("Persons")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(money))
ax.legend()
ax.text(0.55, 0.55, f"{(y == 0).mean():.0%} of adults\nspend $0",
        transform=ax.transAxes, fontsize=10)

ax = axes[1]
pos = y[y > 0]
for label, series, color in [
        ("No diabetes", pos[d[y > 0] == 0], BLUE),
        ("Diabetes", pos[d[y > 0] == 1], ORANGE)]:
    ax.hist(np.log10(series), bins=50, density=True, alpha=0.55,
            color=color, label=label)
ax.set_title("Positive spending, log scale, by diabetes status")
ax.set_xlabel("log10 of expenditure")
ax.set_ylabel("Density")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_expenditure_distribution.png")
plt.close(fig)

# Figure 2: calibration ----------------------------------------------
calib = pd.read_csv(f"{OUT}/table2_calibration.csv")
fig, ax = plt.subplots(figsize=(8.5, 4.2))
rel = calib["synthetic_value"] / calib["published_target"]
ypos = np.arange(len(calib))[::-1]
ax.barh(ypos, rel, color=[GREEN if 0.85 <= r <= 1.2 else ORANGE for r in rel],
        alpha=0.85)
ax.axvline(1.0, color="black", lw=1.2)
ax.set_yticks(ypos)
ax.set_yticklabels(calib["moment"])
ax.set_xlabel("Synthetic value relative to published MEPS benchmark (1.0 = exact)")
ax.set_title("Calibration of the synthetic population")
for yp, r, s, t in zip(ypos, rel, calib["synthetic_value"],
                       calib["published_target"]):
    ax.text(r + 0.02, yp, f"{r:.2f}", va="center", fontsize=9)
ax.set_xlim(0, 1.6)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_calibration.png")
plt.close(fig)

# Figure 3: estimator forest plot ------------------------------------
tab = pd.read_csv(f"{OUT}/table4_causal_estimates.csv")
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ypos = np.arange(len(tab))[::-1]
for yp, (_, row) in zip(ypos, tab.iterrows()):
    color = RED if "Naive" in row["estimator"] else BLUE
    if np.isfinite(row["se"]):
        ax.errorbar(row["estimate"], yp, xerr=1.96 * row["se"], fmt="o",
                    color=color, capsize=3, ms=6)
    else:
        ax.plot(row["estimate"], yp, "o", color=color, ms=6)
ax.axvline(truth["ATE"], color=GREEN, lw=2,
           label=f"True ATE ${truth['ATE']:,.0f}")
ax.axvline(truth["ATT"], color=GREEN, lw=1.2, ls=":",
           label=f"True ATT ${truth['ATT']:,.0f}")
ax.set_yticks(ypos)
ax.set_yticklabels(tab["estimator"])
ax.set_xlabel("Estimated effect of diabetes on annual expenditure")
ax.set_title("Point estimates and 95% intervals against the known truth")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(money))
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_estimator_comparison.png")
plt.close(fig)

# Figure 4: CATE by age, causal forest vs truth ----------------------
cate = np.load("data/cate_hat.npy")
cate_true = np.load("data/cate_true.npy")
age = panel["AGE22X"].values
bins = np.arange(18, 90, 4)
mids = bins[:-1] + 2
idx = np.digitize(age, bins) - 1
tm = [cate_true[idx == i].mean() if (idx == i).sum() > 30 else np.nan
      for i in range(len(mids))]
hm = [cate[idx == i].mean() if (idx == i).sum() > 30 else np.nan
      for i in range(len(mids))]
hs = [cate[idx == i].std() / np.sqrt(max((idx == i).sum(), 1))
      for i in range(len(mids))]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ax.plot(mids, tm, color=GREEN, lw=2.5, label="True CATE (DGP)")
ax.errorbar(mids, hm, yerr=np.array(hs) * 1.96, fmt="o-", color=BLUE,
            lw=1.4, ms=4, capsize=2, label="Causal forest estimate")
ax.set_xlabel("Age")
ax.set_ylabel("Effect of diabetes on annual expenditure")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(money))
ax.set_title("Treatment-effect heterogeneity by age: estimate against truth")
ax.legend()
corr = np.corrcoef(cate, cate_true)[0, 1]
ax.text(0.03, 0.92, f"person-level corr = {corr:.2f}",
        transform=ax.transAxes, fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/fig4_cate_by_age.png")
plt.close(fig)

# Figure 5: SHAP summary ---------------------------------------------
import shap
shap_values = np.load("data/shap_values.npy")
sample = pd.read_csv("data/shap_sample.csv")
nice = {"age": "Age", "female": "Female", "educyr": "Years of education",
        "bmi": "Body mass index", "comorb": "Comorbidity count",
        "srh": "Self-rated health (1-5)", "employed": "Employed",
        "married": "Married", "diabetes": "Diabetes"}
cols = [nice.get(c, c) for c in sample.columns]
plt.figure(figsize=(8.5, 5.5))
shap.summary_plot(shap_values, sample, feature_names=cols, show=False,
                  max_display=12)
plt.title("SHAP values, LightGBM expenditure model", fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/fig5_shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

# Figure 6: Monte Carlo distributions --------------------------------
mc = pd.read_csv(f"{OUT}/mc_draws.csv")
order = ["Naive difference", "OLS with controls", "DML PLR", "DML IRM"]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
data = [mc.loc[mc["estimator"] == e, "bias"] for e in order]
parts = ax.violinplot(data, showmedians=True)
for pc, e in zip(parts["bodies"], order):
    pc.set_facecolor(RED if e == "Naive difference" else BLUE)
    pc.set_alpha(0.6)
ax.axhline(0, color=GREEN, lw=2)
ax.set_xticks(range(1, len(order) + 1))
ax.set_xticklabels(order)
ax.set_ylabel("Bias relative to true ATE")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(money))
cov = mc.groupby("estimator")["covered"].mean()
for i, e in enumerate(order):
    ax.text(i + 1, ax.get_ylim()[1] * 0.92,
            f"coverage {cov[e]:.0%}", ha="center", fontsize=9)
ax.set_title("Sampling distribution of bias over 30 Monte Carlo draws")
fig.tight_layout()
fig.savefig(f"{OUT}/fig6_mc_bias.png")
plt.close(fig)

print("figures written")
