"""
Estimator suite.

Prediction track: OLS, Random Forest, XGBoost, LightGBM, evaluated on a
held-out test split. These answer "how well can expenditure be
predicted", which is not the causal question but motivates flexible
nuisance models.

Causal track: naive difference in means, OLS with linear controls, a
GLM with log link, inverse probability weighting, DML partially linear
(PLR), DML interactive (IRM / AIPW), and a causal forest for
heterogeneous effects. Every point estimate is compared with the DGP's
known ground truth.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

import doubleml as dml
from econml.dml import CausalForestDML

SEED = 20260806


def _lgb_reg(**kw):
    base = dict(n_estimators=400, learning_rate=0.05, num_leaves=31,
                min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                random_state=SEED, verbose=-1)
    base.update(kw)
    return LGBMRegressor(**base)


def _lgb_clf(**kw):
    base = dict(n_estimators=400, learning_rate=0.05, num_leaves=31,
                min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                random_state=SEED, verbose=-1)
    base.update(kw)
    return LGBMClassifier(**base)


# ----------------------------------------------------------------------
# Prediction track
# ----------------------------------------------------------------------
def prediction_benchmark(X, y, d):
    Xd = X.copy()
    Xd["diabetes"] = d.values
    Xtr, Xte, ytr, yte = train_test_split(Xd, y, test_size=0.25,
                                          random_state=SEED)
    models = {
        "OLS": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=20, n_jobs=-1,
            random_state=SEED),
        "XGBoost": XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED,
            n_jobs=-1),
        "LightGBM": _lgb_reg(),
    }
    rows, fitted = [], {}
    for name, mod in models.items():
        mod.fit(Xtr, ytr)
        pred = np.maximum(mod.predict(Xte), 0)
        rows.append({
            "model": name,
            "test_R2": r2_score(yte, pred),
            "test_MAE": mean_absolute_error(yte, pred),
            "test_RMSE": float(np.sqrt(np.mean((yte - pred) ** 2))),
        })
        fitted[name] = mod
    return pd.DataFrame(rows), fitted, (Xtr, Xte, ytr, yte)


# ----------------------------------------------------------------------
# Causal track
# ----------------------------------------------------------------------
def naive_gap(y, d):
    y1, y0 = y[d == 1], y[d == 0]
    est = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return est, se


def ols_adjusted(X, y, d):
    Z = sm.add_constant(pd.concat(
        [pd.Series(d.values, name="D", index=X.index), X], axis=1))
    fit = sm.OLS(y, Z).fit(cov_type="HC1")
    return fit.params["D"], fit.bse["D"]


def glm_log_link(X, y, d):
    """Gaussian GLM with log link on y+1; effect reported as the average
    marginal dollar effect of switching D from 0 to 1."""
    Z = sm.add_constant(pd.concat(
        [pd.Series(d.values, name="D", index=X.index), X], axis=1))
    fit = sm.GLM(y + 1, Z, family=sm.families.Gaussian(
        sm.families.links.Log())).fit()
    Z1, Z0 = Z.copy(), Z.copy()
    Z1["D"], Z0["D"] = 1, 0
    ame = float(np.mean(fit.predict(Z1) - fit.predict(Z0)))
    # delta-method SE omitted deliberately; reported without CI
    return ame, np.nan


def ipw(X, y, d, trim=0.01):
    ps_model = _lgb_clf()
    ps = _cross_fit_propensity(ps_model, X, d)
    ps = np.clip(ps, trim, 1 - trim)
    w1 = d / ps
    w0 = (1 - d) / (1 - ps)
    est = np.sum(w1 * y) / np.sum(w1) - np.sum(w0 * y) / np.sum(w0)
    # normalized-IPW influence-function SE
    mu1 = np.sum(w1 * y) / np.sum(w1)
    mu0 = np.sum(w0 * y) / np.sum(w0)
    inf = w1 * (y - mu1) - w0 * (y - mu0)
    se = float(np.std(inf, ddof=1) / np.sqrt(len(y)))
    return est, se


def _cross_fit_propensity(model, X, d, folds=3):
    from sklearn.model_selection import StratifiedKFold
    ps = np.zeros(len(d), dtype=float)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    for tr, te in skf.split(X, d):
        model.fit(X.iloc[tr], d.iloc[tr])
        ps[te] = model.predict_proba(X.iloc[te])[:, 1]
    return ps


def dml_plr(X, y, d, n_folds=3, seed=SEED):
    np.random.seed(seed)  # DoubleML draws its folds from the global RNG
    data = dml.DoubleMLData.from_arrays(X.values, y.values, d.values)
    obj = dml.DoubleMLPLR(
        data, ml_l=_lgb_reg(random_state=seed),
        ml_m=_lgb_clf(random_state=seed),
        n_folds=n_folds)
    obj.fit()
    return float(obj.coef[0]), float(obj.se[0])


def dml_irm(X, y, d, n_folds=3, seed=SEED):
    np.random.seed(seed + 1)  # DoubleML draws its folds from the global RNG
    data = dml.DoubleMLData.from_arrays(X.values, y.values, d.values)
    obj = dml.DoubleMLIRM(
        data, ml_g=_lgb_reg(random_state=seed),
        ml_m=_lgb_clf(random_state=seed),
        n_folds=n_folds, trimming_threshold=0.01)
    obj.fit()
    return float(obj.coef[0]), float(obj.se[0])


def causal_forest(X, y, d):
    cf = CausalForestDML(
        model_y=_lgb_reg(), model_t=_lgb_clf(),
        discrete_treatment=True, n_estimators=600,
        min_samples_leaf=40, max_samples=0.45,
        random_state=SEED, cv=3)
    cf.fit(y.values, d.values, X=X.values)
    cate = cf.effect(X.values).ravel()
    lb, ub = cf.effect_interval(X.values, alpha=0.05)
    ate = float(cate.mean())
    ate_inf = cf.ate_inference(X=X.values)
    ate_se = float(np.asarray(ate_inf.stderr_mean).ravel()[0])
    return cf, cate, lb.ravel(), ub.ravel(), ate, ate_se


# ----------------------------------------------------------------------
# Monte Carlo benchmark
# ----------------------------------------------------------------------
def monte_carlo(generate_fn, n_reps=30, n=8000, base_seed=7000):
    """Repeated draws from the DGP; measures bias, RMSE and 95% CI
    coverage of the main estimators against the per-draw true ATE."""
    from src.etl import feature_matrix
    rows = []
    for r in range(n_reps):
        df, truth = generate_fn(n=n, seed=base_seed + r)
        X = feature_matrix(df)
        y, d = df["TOTEXP22"], df["DIABDX_M18"]
        ate = truth["ATE"]

        est, se = naive_gap(y, d)
        rows.append(dict(rep=r, estimator="Naive difference", est=est,
                         se=se, truth=ate))
        est, se = ols_adjusted(X, y, d)
        rows.append(dict(rep=r, estimator="OLS with controls", est=est,
                         se=se, truth=ate))
        est, se = dml_plr(X, y, d, seed=base_seed + r)
        rows.append(dict(rep=r, estimator="DML PLR", est=est, se=se,
                         truth=ate))
        est, se = dml_irm(X, y, d, seed=base_seed + r)
        rows.append(dict(rep=r, estimator="DML IRM", est=est, se=se,
                         truth=ate))
    mc = pd.DataFrame(rows)
    mc["bias"] = mc["est"] - mc["truth"]
    mc["covered"] = ((mc["truth"] >= mc["est"] - 1.96 * mc["se"]) &
                     (mc["truth"] <= mc["est"] + 1.96 * mc["se"]))
    summary = mc.groupby("estimator").agg(
        mean_bias=("bias", "mean"),
        rmse=("bias", lambda b: float(np.sqrt(np.mean(b ** 2)))),
        coverage_95=("covered", "mean"),
        mean_se=("se", "mean"),
    ).reset_index()
    return mc, summary
