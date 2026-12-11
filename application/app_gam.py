"""
Application study (Section 5): the non-inferiority selection procedure on real business data.

For every dataset, seed and model it:
  1. splits the data 50% training / 25% selection / 25% test (stratified),
  2. tunes the model on the training part (random search, 3-fold CV, Brier score)
     and refits it, measuring the energy of both stages with CodeCarbon,
  3. saves the predicted probability for every selection and test observation.
Saving the predictions means the selection procedure can be re-run at any time
without retraining. analyse() then applies the procedure and the comparison rules.
Datasets, models and preprocessing follow the ICBELTS-2027 benchmark (TabNet dropped).
"""
import os, json, time, uuid, platform, warnings
import numpy as np
import pandas as pd
from scipy.stats import norm, loguniform, randint, uniform
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
CONFIG = dict(
    datasets=["german_credit", "telco_churn", "bank_marketing",
              "online_shoppers", "credit_default", "give_me_credit"],
    models=["LR", "DT", "RF", "XGB", "LGBM", "MLP"],
    seeds=[0, 1, 2, 3, 4],
    n_trials=20, cv_folds=3,
    max_rows=20000,                 # larger datasets are subsampled (stratified) to this size
    n_jobs=1,                       # one CPU thread per model, as in the ICBELTS benchmark
    grid_factor=0.727,              # kg CO2 per kWh, India 2023-24 (CEA v20)
    alpha=0.05,
    rel_margins=[0.01, 0.02, 0.04], # Brier margin = c * prevalence * (1 - prevalence)
    auc_margins=[0.005, 0.01, 0.02],
    n_boot=1000,                    # paired bootstrap draws for the AUC version
    out_dir="gam_application",
)
FULL_NAME = {"LR": "Logistic regression", "DT": "Decision tree", "RF": "Random forest",
             "XGB": "XGBoost", "LGBM": "LightGBM", "MLP": "Multilayer perceptron"}

# ----------------------------------------------------------------------------
# DATASETS (same loaders as the ICBELTS benchmark)
# ----------------------------------------------------------------------------
def _finish(X, y):
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype(str).astype(object)
    return X.reset_index(drop=True), np.asarray(y).astype(int)

def load_telco_churn():
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    df = pd.read_csv(url)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return _finish(df.drop(columns=["customerID", "Churn"]), (df["Churn"] == "Yes").astype(int))

def load_german_credit():
    url = "https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv"
    df = pd.read_csv(url)
    return _finish(df.drop(columns=["credit_risk"]), (df["credit_risk"] == 0).astype(int))

def load_bank_marketing():
    url = "https://raw.githubusercontent.com/selva86/datasets/master/bank-full.csv"
    df = pd.read_csv(url, sep=";")
    return _finish(df.drop(columns=["y", "duration"]), (df["y"] == "yes").astype(int))

def _load_openml(data_id):
    from sklearn.datasets import fetch_openml
    d = fetch_openml(data_id=data_id, as_frame=True)
    y = d.target.astype(str)
    return _finish(d.data, (y == y.value_counts().idxmin()).astype(int))

LOADERS = {
    "german_credit": load_german_credit,
    "telco_churn": load_telco_churn,
    "bank_marketing": load_bank_marketing,
    "online_shoppers": lambda: _load_openml(46947),
    "credit_default": lambda: _load_openml(42477),
    "give_me_credit": lambda: _load_openml(46929),
}

def load_data(names=None):
    data = {}
    for name in names or CONFIG["datasets"]:
        try:
            X, y = LOADERS[name]()
            if CONFIG["max_rows"] and len(X) > CONFIG["max_rows"]:
                X, _, y, _ = train_test_split(X, y, train_size=CONFIG["max_rows"], stratify=y,
                                              random_state=0)
                X = X.reset_index(drop=True)
            data[name] = (X, y)
            print(f"LOADED   {name:16s} rows={len(X):>7,}  features={X.shape[1]:>3}  "
                  f"event rate={y.mean():.3f}")
        except Exception as e:
            print(f"SKIPPED  {name:16s} could not load: {type(e).__name__}: {str(e)[:90]}")
    return data

# ----------------------------------------------------------------------------
# MODELS (ICBELTS search ranges; TabNet dropped)
# ----------------------------------------------------------------------------
def make_model(name, seed):
    nj = CONFIG["n_jobs"]
    if name == "LR":
        return LogisticRegression(max_iter=2000, random_state=seed), {"C": loguniform(1e-3, 1e2)}
    if name == "DT":
        return DecisionTreeClassifier(random_state=seed), {
            "max_depth": randint(2, 16), "min_samples_leaf": randint(1, 51)}
    if name == "RF":
        return RandomForestClassifier(n_jobs=nj, random_state=seed), {
            "n_estimators": randint(100, 501), "max_depth": randint(3, 21),
            "min_samples_leaf": randint(1, 21), "max_features": uniform(0.2, 0.6)}
    if name == "XGB":
        return XGBClassifier(tree_method="hist", n_jobs=nj, random_state=seed,
                             eval_metric="logloss", verbosity=0), {
            "n_estimators": randint(100, 601), "learning_rate": loguniform(0.01, 0.3),
            "max_depth": randint(2, 9), "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4)}
    if name == "LGBM":
        return LGBMClassifier(n_jobs=nj, random_state=seed, verbose=-1, subsample_freq=1), {
            "n_estimators": randint(100, 601), "learning_rate": loguniform(0.01, 0.3),
            "num_leaves": randint(8, 129), "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4)}
    if name == "MLP":
        return MLPClassifier(max_iter=200, early_stopping=True, random_state=seed), {
            "hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
            "alpha": loguniform(1e-5, 1e-2), "learning_rate_init": loguniform(1e-4, 1e-2)}
    raise ValueError(name)

def make_preprocessor(X):
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:                                  # scikit-learn < 1.2
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("ohe", ohe)]), cat),
    ])

# ----------------------------------------------------------------------------
# ENERGY MEASUREMENT
# ----------------------------------------------------------------------------
_TRACKER = None

def start_tracker():
    global _TRACKER
    from codecarbon import OfflineEmissionsTracker
    _TRACKER = OfflineEmissionsTracker(country_iso_code="IND", measure_power_secs=1,
                                       save_to_file=False, log_level="error")
    _TRACKER.start()
    _TRACKER.start_task("warmup"); _TRACKER.stop_task()
    return _TRACKER

def measure(fn):
    t0 = time.perf_counter()
    _TRACKER.start_task(uuid.uuid4().hex)
    try:
        out = fn()
    finally:
        d = _TRACKER.stop_task()
    return out, float(d.energy_consumed), time.perf_counter() - t0

def provenance():
    import codecarbon, xgboost, lightgbm
    mode = "unknown"
    try:
        for h in _TRACKER._hardware:
            if type(h).__name__ == "CPU":
                mode = str(getattr(h, "_mode", "unknown"))
    except Exception:
        pass
    return {"python": platform.python_version(), "platform": platform.platform(),
            "cpu_model": str(_TRACKER._conf.get("cpu_model", "unknown")), "cpu_count": os.cpu_count(),
            "codecarbon": codecarbon.__version__, "codecarbon_cpu_power_mode": mode,
            "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__, **{k: v for k, v in CONFIG.items() if k != "datasets"}}

# ----------------------------------------------------------------------------
# ONE RUN: dataset x seed x model
# ----------------------------------------------------------------------------
def split3(X, y, seed):
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, train_size=0.5, stratify=y, random_state=seed)
    sel, te = train_test_split(rest, train_size=0.5, stratify=y[rest], random_state=seed)
    return tr, sel, te

def run_one(ds, X, y, model, seed, pred_dir):
    tr, sel, te = split3(X, y, seed)
    est, space = make_model(model, seed)
    pipe = Pipeline([("prep", make_preprocessor(X.iloc[tr])), ("model", est)])
    search = RandomizedSearchCV(pipe, {f"model__{k}": v for k, v in space.items()},
                                n_iter=CONFIG["n_trials"], scoring="neg_brier_score", refit=False,
                                cv=StratifiedKFold(CONFIG["cv_folds"], shuffle=True, random_state=seed),
                                random_state=seed, n_jobs=1, error_score="raise")
    _, tune_kwh, tune_s = measure(lambda: search.fit(X.iloc[tr], y[tr]))
    pipe.set_params(**search.best_params_)
    _, train_kwh, train_s = measure(lambda: pipe.fit(X.iloc[tr], y[tr]))
    p_sel = pipe.predict_proba(X.iloc[sel])[:, 1]
    p_te = pipe.predict_proba(X.iloc[te])[:, 1]
    pd.DataFrame({"row": np.r_[sel, te], "part": ["sel"] * len(sel) + ["test"] * len(te),
                  "y": np.r_[y[sel], y[te]], "p": np.r_[p_sel, p_te]}
                 ).to_csv(os.path.join(pred_dir, f"{ds}_s{seed}_{model}.csv.gz"), index=False)
    return {"dataset": ds, "seed": seed, "model": model, "n_rows": len(y),
            "n_train": len(tr), "n_sel": len(sel), "n_test": len(te), "prev_train": float(y[tr].mean()),
            "tune_kwh": tune_kwh, "train_kwh": train_kwh, "dev_kwh": tune_kwh + train_kwh,
            "tune_s": tune_s, "train_s": train_s,
            "test_brier": float(np.mean((y[te] - p_te) ** 2)), "test_auc": float(roc_auc_score(y[te], p_te)),
            "best_params": json.dumps({k.replace("model__", ""): (v if isinstance(v, (int, float, str)) else str(v))
                                       for k, v in search.best_params_.items()}, default=float)}

def run_all(data, out_dir=None):
    out = out_dir or CONFIG["out_dir"]
    pred_dir = os.path.join(out, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    if _TRACKER is None:
        start_tracker()
    with open(os.path.join(out, "provenance.json"), "w") as f:
        json.dump(provenance(), f, indent=2)
    rf = os.path.join(out, "runs.csv")
    done = set()
    if os.path.exists(rf):
        prev = pd.read_csv(rf)
        done = set(zip(prev.dataset, prev.seed, prev.model))
        print(f"Resuming: {len(done)} runs already saved.")
    todo = [(d, s, m) for d in data for s in CONFIG["seeds"] for m in CONFIG["models"]
            if (d, s, m) not in done]
    print(f"Runs to do: {len(todo)}")
    t0 = time.perf_counter()
    for i, (d, s, m) in enumerate(todo, 1):
        X, y = data[d]
        row = run_one(d, X, y, m, s, pred_dir)
        pd.DataFrame([row]).to_csv(rf, mode="a", index=False, header=not os.path.exists(rf))
        el = time.perf_counter() - t0
        print(f"[{i:>3}/{len(todo)}] {d:16s} seed {s}  {m:5s} Brier={row['test_brier']:.4f} "
              f"AUC={row['test_auc']:.4f}  dev={row['dev_kwh']*1000:7.3f} Wh  "
              f"elapsed={el/60:6.1f} min  est. left={(el/i)*(len(todo)-i)/60:6.1f} min", flush=True)
    return pd.read_csv(rf)

# ----------------------------------------------------------------------------
# SELECTION PROCEDURE AND COMPARISON RULES
# ----------------------------------------------------------------------------
def holm_reject(pvals, alpha):
    pvals = np.asarray(pvals, dtype=float)
    reject = np.zeros(len(pvals), dtype=bool)
    for j, i in enumerate(np.argsort(pvals)):
        if pvals[i] <= alpha / (len(pvals) - j):
            reject[i] = True
        else:
            break
    return reject

def ni_p_brier(d, delta):
    """H0: mean(d) >= delta, d = loss_k - loss_ref (lower loss is better)."""
    se = d.std(ddof=1) / np.sqrt(len(d))
    return (0.0 if d.mean() < delta else 1.0) if se == 0 else float(norm.cdf((d.mean() - delta) / se))

def ni_p_auc(y, p_k, p_ref, delta, boot):
    """H0: AUC_ref - AUC_k >= delta, standard error from a paired bootstrap of the test set."""
    gap = roc_auc_score(y, p_ref) - roc_auc_score(y, p_k)
    g = []
    for b in boot:
        yb = y[b]
        if yb.min() == yb.max():
            continue
        g.append(roc_auc_score(yb, p_ref[b]) - roc_auc_score(yb, p_k[b]))
    se = float(np.std(g, ddof=1))
    return (0.0 if gap < delta else 1.0) if se == 0 else float(norm.cdf((gap - delta) / se))

def select_one(P, runs, alpha, rel_margins, auc_margins, n_boot, seed):
    """P: dict model -> DataFrame(row, part, y, p) for one dataset and seed.
    runs: rows of runs.csv for that dataset and seed. Returns one row per rule and margin."""
    order = runs.sort_values("dev_kwh")["model"].tolist()          # cheapest first, measured
    cost = runs.set_index("model")["dev_kwh"]
    sel = {m: P[m][P[m].part == "sel"].sort_values("row") for m in order}
    te = {m: P[m][P[m].part == "test"].sort_values("row") for m in order}
    y_sel, y_te = sel[order[0]].y.values, te[order[0]].y.values
    ps = {m: sel[m].p.values for m in order}
    pt = {m: te[m].p.values for m in order}
    Ls = {m: (y_sel - ps[m]) ** 2 for m in order}
    Lt = {m: (y_te - pt[m]) ** 2 for m in order}
    prev = float(runs["prev_train"].iloc[0])
    auc_t = {m: roc_auc_score(y_te, pt[m]) for m in order}
    brier_t = {m: Lt[m].mean() for m in order}
    best_b = min(order, key=lambda m: brier_t[m])
    best_a = max(order, key=lambda m: auc_t[m])
    rng = np.random.default_rng(seed)
    boot = rng.integers(0, len(y_te), size=(n_boot, len(y_te)))
    cheapest = lambda ms: min(ms, key=lambda m: cost[m])
    rows = []

    def add(rule, metric, margin, chosen, ref=None):
        most_acc = best_b if metric == "Brier" else best_a
        rows.append(dict(rule=rule, metric=metric, margin=margin, selected=chosen, reference=ref,
                         most_accurate=most_acc,
                         energy_saved_pct=100 * (1 - cost[chosen] / cost[most_acc]),
                         brier_given_up=brier_t[chosen] - brier_t[best_b],
                         auc_given_up=auc_t[best_a] - auc_t[chosen]))

    # Proposed procedure, Brier score
    ref_b = min(order, key=lambda m: Ls[m].mean())
    for c in rel_margins:
        delta = c * prev * (1 - prev)
        others = [m for m in order if m != ref_b]
        rej = holm_reject([ni_p_brier(Lt[m] - Lt[ref_b], delta) for m in others], alpha)
        add("Proposed (Holm)", "Brier", c, cheapest([ref_b] + [m for m, r in zip(others, rej) if r]), ref_b)
    # Proposed procedure, AUC
    ref_a = max(order, key=lambda m: roc_auc_score(y_sel, ps[m]))
    for delta in auc_margins:
        others = [m for m in order if m != ref_a]
        rej = holm_reject([ni_p_auc(y_te, pt[m], pt[ref_a], delta, boot) for m in others], alpha)
        add("Proposed (Holm)", "AUC", delta, cheapest([ref_a] + [m for m, r in zip(others, rej) if r]), ref_a)
    # Comparison rules on the test set
    n = len(y_te)
    se_best = Lt[best_b].std(ddof=1) / np.sqrt(n)
    add("Most accurate", "Brier", None, best_b)
    add("Most accurate", "AUC", None, best_a)
    add("One-SE rule", "Brier", None, cheapest([m for m in order if brier_t[m] <= brier_t[best_b] + se_best]))
    ns = [best_b]
    for m in order:
        if m == best_b:
            continue
        d = Lt[m] - Lt[best_b]; se = d.std(ddof=1) / np.sqrt(n)
        if se > 0 and 2 * (1 - norm.cdf(abs(d.mean()) / se)) > 0.05:
            ns.append(m)
    add("No significant difference", "Brier", None, cheapest(ns))
    for delta in auc_margins:      # the ICBELTS rule: within delta of the best AUC, no test
        add("ICBELTS rule (no test)", "AUC", delta, cheapest([m for m in order if auc_t[m] >= auc_t[best_a] - delta]))
    return rows

def analyse(out_dir=None):
    out = out_dir or CONFIG["out_dir"]
    runs = pd.read_csv(os.path.join(out, "runs.csv"))
    rows = []
    for (ds, seed), r in runs.groupby(["dataset", "seed"]):
        if set(r.model) != set(CONFIG["models"]):
            print(f"{ds} seed {seed}: incomplete ({len(r)} of {len(CONFIG['models'])} models), skipped")
            continue
        P = {m: pd.read_csv(os.path.join(out, "predictions", f"{ds}_s{seed}_{m}.csv.gz"))
             for m in CONFIG["models"]}
        for row in select_one(P, r, CONFIG["alpha"], CONFIG["rel_margins"], CONFIG["auc_margins"],
                              CONFIG["n_boot"], seed):
            rows.append(dict(dataset=ds, seed=seed, n_test=int(r.n_test.iloc[0]), **row))
    sel = pd.DataFrame(rows)
    sel.to_csv(os.path.join(out, "selections.csv"), index=False)
    return sel

def summarise(sel):
    """One row per dataset, rule, metric and margin: the choices over seeds and the average saving."""
    def choices(s):
        vc = s.value_counts()
        return ", ".join(f"{m} ×{k}" for m, k in vc.items())
    g = sel.groupby(["dataset", "rule", "metric", "margin"], dropna=False, sort=False)
    return g.agg(seeds=("seed", "nunique"), choices=("selected", choices),
                 energy_saved_pct=("energy_saved_pct", "mean"),
                 brier_given_up=("brier_given_up", "mean"),
                 auc_given_up=("auc_given_up", "mean")).reset_index()

def energy_table(out_dir=None):
    out = out_dir or CONFIG["out_dir"]
    runs = pd.read_csv(os.path.join(out, "runs.csv"))
    t = runs.groupby(["dataset", "model"]).agg(dev_wh=("dev_kwh", lambda s: 1000 * s.mean()),
                                               test_brier=("test_brier", "mean"),
                                               test_auc=("test_auc", "mean")).reset_index()
    lr = t[t.model == "LR"].set_index("dataset")["dev_wh"]
    t["energy_ratio_vs_LR"] = t["dev_wh"] / t["dataset"].map(lr)
    t["dev_g_co2"] = t["dev_wh"] / 1000 * CONFIG["grid_factor"] * 1000
    return t
