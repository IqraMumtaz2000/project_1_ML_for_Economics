# Diabetes and healthcare expenditure: a ground-truth benchmark for causal machine learning

Code, data and an executed analysis notebook for the project
"Estimating the causal effect of diabetes on annual healthcare
expenditure with double machine learning: a MEPS-calibrated
ground-truth benchmark". The project asks a question the
applied literature usually cannot answer: when health economists apply
double machine learning to expenditure data, how far are the estimates
from the truth? On real survey data nobody knows the truth. Here the
truth is built in.

## What this is

A synthetic population of 25,000 U.S. adults, calibrated to published
moments of the Medical Expenditure Panel Survey (MEPS) and to the
American Diabetes Association's cost-of-diabetes estimates, with a known
treatment assignment model and a known conditional average treatment
effect. Because the data generating process is fully specified, every
estimator's bias is measurable rather than argued about. Variable names
follow the AHRQ Full Year Consolidated public use file conventions
(TOTEXP22, DIABDX_M18, AGE22X, POVCAT22, INSCOV22), so the same
pipeline runs on the real HC-243 file once downloaded from
meps.ahrq.gov.

## Layout

```
src/dgp.py        MEPS-calibrated data generating process, ground truth
src/etl.py        validation, SQLite relational schema, feature matrix,
                  Power BI star-schema export
src/models.py     estimators: naive, OLS, GLM, IPW, DML PLR, DML IRM,
                  causal forest; Monte Carlo benchmark
src/figures.py    standalone figure scripts
run_pipeline.py   end-to-end run (about 5 minutes on 4 cores)
analysis_notebook.ipynb   the main deliverable: twelve steps, code and
                  interpretation aligned, executed with all outputs
build_notebook.py rebuilds the notebook source from scratch
POWERBI_GUIDE.md  step-by-step dashboard build from the star schema
data/             generated data, SQLite database, CATE arrays
output/           tables (CSV), figures (PNG), Power BI export
```

## Reproduction

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace analysis_notebook.ipynb
```

The notebook regenerates the population, the SQLite database, the Power
BI export and every table and figure it shows. `run_pipeline.py` remains
available for a scripted end-to-end run that also writes the CSV tables
and PNG figures to `output/`. All double machine learning fold draws are
seeded, so repeated runs reproduce every estimate exactly.

Seeds are fixed. The main run uses n = 25,000 and seed 20260806; the
Monte Carlo benchmark draws 30 independent populations of n = 8,000.

## Running on real MEPS

1. Download the Full Year Consolidated file (e.g. HC-243 for 2022) from
   the MEPS data portal and the corresponding Medical Conditions file.
2. Construct COMORB_K as a count of priority conditions (hypertension,
   high cholesterol, coronary heart disease, arthritis, asthma) from
   the conditions file.
3. Recode DIABDX_M18 to {0, 1}, drop proxy codes below zero, restrict
   to ages 18 to 85, then pass the frame to `etl.validate` and
   `etl.build_database`. Everything downstream is unchanged.
4. Use survey weights (PERWT22F) and the variance strata (VARSTR,
   VARPSU) for population-level inference. The synthetic benchmark is
   self-weighted, so weighting code is not included here.

## Headline results

| Estimator | Estimate | Bias vs true ATE ($5,834) |
|---|---|---|
| Naive difference in means | $14,934 | +156% |
| OLS with linear controls | $9,112 | +56% |
| GLM log link (average marginal effect) | $4,982 | -15% |
| IPW, LightGBM propensity | $5,190 | -11% |
| DML partially linear (PLR) | $7,828 | +34% |
| DML interactive (IRM/AIPW) | $6,284 | +8% |
| Causal forest (mean CATE) | $6,189 | +6% |

Over 30 Monte Carlo replications the IRM estimator achieves 97%
coverage of the true ATE at the nominal 95% level; OLS with the same
covariates covers 23% of the time. The PLR result is not a failure of
the method. Under heterogeneous effects PLR targets a reweighted
average that sits between the ATE ($5,834) and the ATT ($8,730), and
that is where it lands. Choosing the estimand is as consequential as
choosing the estimator.

## License and citation

MIT for code. The synthetic data are free to reuse. If the benchmark is
useful in your own work, please cite this repository.
