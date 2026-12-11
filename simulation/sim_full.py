"""
Full simulation study: non-inferiority selection of the cheapest adequate model.
Section 4 of the Journal of Applied Statistics paper (design described in the manuscript).

What it does
  - 18 scenarios: 3 signal shapes x 2 prevalences x 3 sample sizes
  - 5 candidate models ranked by cost: LR < ENet < XGB < Tree < RF (order set after the pilot)
  - 7 selection rules: P-Holm, P-RW, P-IUT (proposed) and C-Best, C-1SE, C-NS, C-MCS
  - 3 margins on the Brier score
  - true Brier score of every fitted model from a large independent sample
Results are saved after every scenario, so an interrupted run can be resumed.
"""

import os, time, json, warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier
import sklearn
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIGURATION  (change these, nothing else)
# ----------------------------------------------------------------------------
CONFIG = dict(
    reps=500,                        # replications per scenario
    batch=25,                        # results saved every `batch` replications (resume point)
    shapes=["S1", "S2", "S3"],       # linear, moderate, strong non-linearity
    prevalences=[0.50, 0.10],
    sizes=[1000, 5000, 20000],       # total n; split 50% train, 25% selection, 25% test
    rel_margins=[0.01, 0.02, 0.04],  # margin = c * prev * (1 - prev): a share of the baseline Brier score
    alpha=0.05,                      # level for the proposed procedures
    mcs_alpha=0.10,                  # Hansen et al. model confidence set at 90%
    n_boot=500,                      # bootstrap draws for P-RW and C-MCS
    n_truth=100_000,                 # size of the large sample used for true losses
    target_auc=0.80,                 # best achievable AUC in every scenario
    p=10, rho=0.5,                   # predictors and their AR(1) correlation
    rf_trees=200,
    out_dir="gam_full_results",
    base_seed=20261208,
)

# Cost order, cheapest first, as measured in the pilot (8 Dec 2026).
# The selection rules pick the earliest adequate model in this list.
MODELS = ["LR", "ENet", "XGB", "Tree", "RF"]
METHODS = ["P-Holm", "P-RW", "P-IUT", "C-Best", "C-1SE", "C-NS", "C-MCS"]


# ----------------------------------------------------------------------------
# DATA-GENERATING MECHANISMS
# ----------------------------------------------------------------------------
def make_X(n, rng, p=CONFIG["p"], rho=CONFIG["rho"]):
    """Multivariate normal predictors with AR(1) correlation."""
    idx = np.arange(p)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    L = np.linalg.cholesky(cov)
    return rng.standard_normal((n, p)) @ L.T


def raw_signal(X, shape):
    if shape == "S1":       # linear in five predictors
        b = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
        return X[:, :5] @ b
    if shape == "S2":       # linear + two interactions + one quadratic
        return (0.5 * X[:, :5].sum(axis=1)
                + X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3] + 0.7 * X[:, 4] ** 2)
    if shape == "S3":       # Friedman-type: strongly non-linear
        return (2.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
                + 1.5 * (X[:, 2] - 0.5) ** 2
                + 2.0 * ((X[:, 3] > 0) & (X[:, 4] > 0))
                + np.abs(X[:, 5]))
    raise ValueError(shape)


def soft_auc(score, prob):
    """Expected AUC of `score` when the outcome is Bernoulli(prob); ties count 1/2."""
    order = np.argsort(score, kind="mergesort")
    s, w_pos, w_neg = score[order], prob[order], 1.0 - prob[order]
    # group ties
    uniq, start = np.unique(s, return_index=True)
    pos = np.add.reduceat(w_pos, start)
    neg = np.add.reduceat(w_neg, start)
    neg_below = np.cumsum(neg) - neg
    num = np.sum(pos * (neg_below + 0.5 * neg))
    return num / (pos.sum() * neg.sum())


def solve_intercept(z, prev):
    lo, hi = -30.0, 30.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.mean(1 / (1 + np.exp(-(mid + z)))) < prev:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def calibrate(shape, prev, target_auc, seed):
    """Find scale c and intercept a so that the true model has the target AUC and prevalence."""
    rng = np.random.default_rng(seed)
    X = make_X(200_000, rng)
    g = raw_signal(X, shape)
    mu, sd = g.mean(), g.std()
    g = (g - mu) / sd
    lo, hi = 0.01, 10.0
    for _ in range(50):
        c = (lo + hi) / 2
        a = solve_intercept(c * g, prev)
        prob = 1 / (1 + np.exp(-(a + c * g)))
        if soft_auc(g, prob) < target_auc:
            lo = c
        else:
            hi = c
    c = (lo + hi) / 2
    a = solve_intercept(c * g, prev)
    return dict(mu=mu, sd=sd, c=c, a=a)


def true_prob(X, shape, cal):
    g = (raw_signal(X, shape) - cal["mu"]) / cal["sd"]
    return 1 / (1 + np.exp(-(cal["a"] + cal["c"] * g)))


# ----------------------------------------------------------------------------
# CANDIDATE MODELS  (all tuning uses the training set only)
# ----------------------------------------------------------------------------
def _sk_major_minor():
    v = sklearn.__version__.split(".")
    return int(v[0]), int(v[1])


def make_enet():
    kw = dict(Cs=5, cv=3, l1_ratios=[0.5], solver="saga", max_iter=2000,
              scoring="neg_brier_score", n_jobs=1)
    if _sk_major_minor() < (1, 8):          # older scikit-learn needs the penalty argument
        kw["penalty"] = "elasticnet"
    return make_pipeline(StandardScaler(), LogisticRegressionCV(**kw))


def fit_model(name, X, y, seed):
    if name == "LR":
        m = LogisticRegression(C=1e10, max_iter=2000)   # effectively unpenalised
    elif name == "ENet":
        m = make_enet()
    elif name == "Tree":
        m = GridSearchCV(DecisionTreeClassifier(random_state=seed),
                         {"max_depth": [3, 5, 8], "min_samples_leaf": [10, 50]},
                         cv=3, scoring="neg_brier_score")
    elif name == "RF":
        m = RandomForestClassifier(n_estimators=CONFIG["rf_trees"], min_samples_leaf=5,
                                   n_jobs=-1, random_state=seed)
    elif name == "XGB":
        Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.2, random_state=seed,
                                                stratify=y)
        m = XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=3,
                          subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                          early_stopping_rounds=30, n_jobs=-1, random_state=seed,
                          verbosity=0)
        t0 = time.process_time()
        m.fit(Xtr, ytr, eval_set=[(Xval, yval)], verbose=False)
        return m, time.process_time() - t0
    t0 = time.process_time()
    m.fit(X, y)
    return m, time.process_time() - t0


def predict(m, X):
    return np.clip(m.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)


# ----------------------------------------------------------------------------
# SELECTION RULES  (loss = Brier score; lower is better)
# ----------------------------------------------------------------------------
def holm_reject(pvals, alpha):
    pvals = np.asarray(pvals)
    order = np.argsort(pvals)
    m = len(pvals)
    reject = np.zeros(m, dtype=bool)
    for j, idx in enumerate(order):
        if pvals[idx] <= alpha / (m - j):
            reject[idx] = True
        else:
            break
    return reject


def ni_pvalue(d, delta):
    """One-sided p-value for H0: mean(d) >= delta vs H1: mean(d) < delta."""
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return 0.0 if d.mean() < delta else 1.0
    return norm.cdf((d.mean() - delta) / se)


def cheapest(candidates):
    return int(min(candidates))


def rule_p_holm(L, ref, delta, alpha):
    others = [k for k in range(L.shape[1]) if k != ref]
    pv = [ni_pvalue(L[:, k] - L[:, ref], delta) for k in others]
    rej = holm_reject(pv, alpha)
    adequate = [ref] + [k for k, r in zip(others, rej) if r]
    return cheapest(adequate)


def rule_p_rw(L, ref, delta, alpha, boot_idx):
    """Romano-Wolf stepwise bootstrap for H0k: Delta_k >= delta."""
    others = [k for k in range(L.shape[1]) if k != ref]
    D = L[:, others] - L[:, [ref]]                  # n x (K-1)
    n = D.shape[0]
    dbar = D.mean(0)
    se = D.std(0, ddof=1) / np.sqrt(n)
    se[se == 0] = 1e-12
    Z = (delta - dbar) / se                          # large = evidence of adequacy
    Db = D[boot_idx]                                 # B x n x (K-1)
    dbar_b = Db.mean(1)
    se_b = Db.std(1, ddof=1) / np.sqrt(n)
    se_b[se_b == 0] = 1e-12
    Zb = (dbar[None, :] - dbar_b) / se_b             # null-centred bootstrap statistics
    active = np.ones(len(others), dtype=bool)
    rejected = np.zeros(len(others), dtype=bool)
    while active.any():
        crit = np.quantile(Zb[:, active].max(1), 1 - alpha)
        new = active & (Z > crit)
        if not new.any():
            break
        rejected |= new
        active &= ~new
    adequate = [ref] + [k for k, r in zip(others, rejected) if r]
    return cheapest(adequate)


def rule_p_iut(L, delta, alpha, best_test):
    """Adequate = shown non-inferior to every other model (intersection-union), Holm over K."""
    K = L.shape[1]
    pv = []
    for k in range(K):
        pk = [ni_pvalue(L[:, k] - L[:, j], delta) for j in range(K) if j != k]
        pv.append(max(pk))
    rej = holm_reject(pv, alpha)
    adequate = [k for k in range(K) if rej[k]]
    return cheapest(adequate) if adequate else best_test


def iut_fell_back(L, delta, alpha):
    K = L.shape[1]
    pv = [max(ni_pvalue(L[:, k] - L[:, j], delta) for j in range(K) if j != k) for k in range(K)]
    return not holm_reject(pv, alpha).any()


def rule_c_best(L):
    return int(np.argmin(L.mean(0)))


def rule_c_1se(L):
    means = L.mean(0)
    b = int(np.argmin(means))
    se_b = L[:, b].std(ddof=1) / np.sqrt(L.shape[0])
    return cheapest([k for k in range(L.shape[1]) if means[k] <= means[b] + se_b])


def rule_c_ns(L):
    means = L.mean(0)
    b = int(np.argmin(means))
    ok = [b]
    for k in range(L.shape[1]):
        if k == b:
            continue
        d = L[:, k] - L[:, b]
        se = d.std(ddof=1) / np.sqrt(len(d))
        pval = 2 * (1 - norm.cdf(abs(d.mean()) / se)) if se > 0 else 0.0
        if pval > 0.05:
            ok.append(k)
    return cheapest(ok)


def rule_c_mcs(L, mcs_alpha, boot_idx):
    """Hansen, Lunde & Nason (2011) model confidence set, T_max statistic, iid bootstrap."""
    M = list(range(L.shape[1]))
    Lb_means = L[boot_idx].mean(1)                   # B x K bootstrap means
    Lmeans = L.mean(0)
    while len(M) > 1:
        Lm, Lbm = Lmeans[M], Lb_means[:, M]
        di = Lm - Lm.mean()                           # loss relative to the set average
        dib = Lbm - Lbm.mean(1, keepdims=True)
        var = ((dib - di) ** 2).mean(0)
        var[var == 0] = 1e-24
        t = di / np.sqrt(var)
        tb = (dib - di) / np.sqrt(var)
        pval = np.mean(tb.max(1) >= t.max())
        if pval >= mcs_alpha:
            break
        M.pop(int(np.argmax(t)))                      # drop the worst model
    return cheapest(M)


# ----------------------------------------------------------------------------
# ONE REPLICATION
# ----------------------------------------------------------------------------
def one_rep(shape, prev, n, cal, X_truth, p_truth, seed):
    rng = np.random.default_rng(seed)
    X = make_X(n, rng)
    y = rng.binomial(1, true_prob(X, shape, cal))
    n_tr, n_sel = n // 2, n // 4
    Xtr, ytr = X[:n_tr], y[:n_tr]
    Xsel, ysel = X[n_tr:n_tr + n_sel], y[n_tr:n_tr + n_sel]
    Xte, yte = X[n_tr + n_sel:], y[n_tr + n_sel:]

    K = len(MODELS)
    L_sel = np.empty((len(ysel), K))
    L_te = np.empty((len(yte), K))
    theta = np.empty(K)
    cpu = np.empty(K)
    for k, name in enumerate(MODELS):
        m, cpu[k] = fit_model(name, Xtr, ytr, seed)
        L_sel[:, k] = (ysel - predict(m, Xsel)) ** 2
        L_te[:, k] = (yte - predict(m, Xte)) ** 2
        ph = predict(m, X_truth)
        # exact conditional Brier given X: p(1-p) + (p - p_hat)^2, averaged over the truth sample
        theta[k] = np.mean(p_truth * (1 - p_truth) + (p_truth - ph) ** 2)

    ref = int(np.argmin(L_sel.mean(0)))
    best_true = int(np.argmin(theta))
    boot_idx = rng.integers(0, len(yte), size=(CONFIG["n_boot"], len(yte)))
    best_test = rule_c_best(L_te)

    sel_fixed = {
        "C-Best": best_test,
        "C-1SE": rule_c_1se(L_te),
        "C-NS": rule_c_ns(L_te),
        "C-MCS": rule_c_mcs(L_te, CONFIG["mcs_alpha"], boot_idx),
    }
    rows = []
    for c_rel in CONFIG["rel_margins"]:
        delta = c_rel * prev * (1 - prev)
        sel = dict(sel_fixed)
        sel["P-Holm"] = rule_p_holm(L_te, ref, delta, CONFIG["alpha"])
        sel["P-RW"] = rule_p_rw(L_te, ref, delta, CONFIG["alpha"], boot_idx)
        sel["P-IUT"] = rule_p_iut(L_te, delta, CONFIG["alpha"], best_test)
        adequate_true = [k for k in range(K) if theta[k] - theta[best_true] < delta]
        target = cheapest(adequate_true)
        for meth in METHODS:
            s = sel[meth]
            rows.append(dict(
                shape=shape, prev=prev, n=n, seed=seed, c=c_rel, delta=delta, method=meth,
                iut_fallback=bool(iut_fell_back(L_te, delta, CONFIG["alpha"])) if meth == "P-IUT" else False,
                selected=MODELS[s], ref=MODELS[ref], best_true=MODELS[best_true],
                target=MODELS[target], n_adequate_true=len(adequate_true),
                inadequate_vs_ref=bool(theta[s] - theta[ref] >= delta),
                inadequate_vs_best=bool(theta[s] - theta[best_true] >= delta),
                hit_target=bool(s == target),
                rank_saved=int(best_true - s),
                loss_given_up=float(theta[s] - theta[best_true]),
                **{f"theta_{m}": float(theta[k]) for k, m in enumerate(MODELS)},
                **{f"cpu_{m}": float(cpu[k]) for k, m in enumerate(MODELS)},
            ))
    return rows


# ----------------------------------------------------------------------------
# DRIVER WITH RESUME
# ----------------------------------------------------------------------------
def scenario_seed(shape, prev, n):
    key = f"{shape}|{prev}|{n}"
    return CONFIG["base_seed"] + sum(ord(ch) * (i + 1) for i, ch in enumerate(key)) * 1000


def run_all(config_overrides=None):
    if config_overrides:
        CONFIG.update(config_overrides)
    out = CONFIG["out_dir"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)

    cal_cache = {}
    t_start = time.time()
    for shape in CONFIG["shapes"]:
        for prev in CONFIG["prevalences"]:
            cal = calibrate(shape, prev, CONFIG["target_auc"], CONFIG["base_seed"] + 7)
            rng_t = np.random.default_rng(CONFIG["base_seed"] + 99)
            X_truth = make_X(CONFIG["n_truth"], rng_t)
            p_truth = true_prob(X_truth, shape, cal)
            cal_cache[f"{shape}|{prev}"] = cal
            for n in CONFIG["sizes"]:
                fname = os.path.join(out, f"res_{shape}_p{int(prev*100)}_n{n}.csv")
                if os.path.exists(fname):
                    print(f"skip {fname} (already done)")
                    continue
                t0 = time.time()
                s0 = scenario_seed(shape, prev, n)
                part_dir = os.path.join(out, "parts")
                os.makedirs(part_dir, exist_ok=True)
                tag = f"{shape}_p{int(prev*100)}_n{n}"
                B = CONFIG["batch"]
                for b0 in range(0, CONFIG["reps"], B):
                    pf = os.path.join(part_dir, f"{tag}_b{b0:04d}.csv")
                    if os.path.exists(pf):
                        continue
                    rows = []
                    for r in range(b0, min(b0 + B, CONFIG["reps"])):
                        rows += one_rep(shape, prev, n, cal, X_truth, p_truth, s0 + r)
                    pd.DataFrame(rows).to_csv(pf, index=False)
                    print(f"   {tag}: replications {b0}-{min(b0 + B, CONFIG['reps']) - 1} saved "
                          f"(session time {time.time() - t_start:6.0f}s)", flush=True)
                parts = sorted(f for f in os.listdir(part_dir) if f.startswith(tag + "_b"))
                pd.concat([pd.read_csv(os.path.join(part_dir, f)) for f in parts],
                          ignore_index=True).to_csv(fname, index=False)
                print(f"{shape} prev={prev:.2f} n={n:>6}: {CONFIG['reps']} reps "
                      f"in {time.time()-t0:7.1f}s  (total {time.time()-t_start:7.1f}s)",
                      flush=True)
    with open(os.path.join(out, "calibration.json"), "w") as f:
        json.dump(cal_cache, f, indent=2)
    return load_results(out)


def load_results(out=None):
    out = out or CONFIG["out_dir"]
    files = sorted(f for f in os.listdir(out) if f.startswith("res_") and f.endswith(".csv"))
    return pd.concat([pd.read_csv(os.path.join(out, f)) for f in files], ignore_index=True)


def mcse(p, n):
    return np.sqrt(p * (1 - p) / n)


def summarise(df):
    g = df.groupby(["shape", "prev", "n", "c", "method"], sort=False)
    s = g.agg(reps=("seed", "nunique"),
              err_ref=("inadequate_vs_ref", "mean"),
              err_best=("inadequate_vs_best", "mean"),
              power=("hit_target", "mean"),
              rank_saved=("rank_saved", "mean"),
              loss_given_up=("loss_given_up", "mean"),
              iut_fallback=("iut_fallback", "mean")).reset_index()
    s["mcse_err"] = mcse(s["err_best"], s["reps"])
    return s


def pilot_checks(df):
    """Cost order, adequacy mix and average performance."""
    cpu_cols = [f"cpu_{m}" for m in MODELS]
    reps = df.drop_duplicates(["shape", "prev", "n", "seed"])
    cpu = reps.groupby("n")[cpu_cols].median().round(3)
    cpu.columns = MODELS
    measured = cpu.iloc[-1].sort_values().index.tolist()   # order at the largest n
    mix = (df[df.method == "C-Best"]
           .groupby(["shape", "prev", "c"])["n_adequate_true"]
           .agg(["min", "mean", "max"]).round(2))
    err = (summarise(df)
           .groupby(["method"])[["err_best", "power", "rank_saved"]]
           .mean().round(3).reindex(METHODS))
    return cpu, mix, err, measured


if __name__ == "__main__":
    df = run_all()
    cpu, mix, err, measured = pilot_checks(df)
    print("\nMedian CPU seconds per model (check the cost ordering):\n", cpu)
    print("Cost order assumed:", MODELS, "| measured at largest n:", measured)
    print("\nNumber of truly adequate models (want a mix, not always 1 or 5):\n", mix)
    print("\nAverage over scenarios (see summary.csv for each scenario):\n", err)
    summarise(df).to_csv(os.path.join(CONFIG["out_dir"], "summary.csv"), index=False)
