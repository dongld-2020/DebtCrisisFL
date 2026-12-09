"""
revision_lib.py
===============
Shared utilities for the second-round revision experiments (PeerJ CS,
Reviewer 4 / Reviewer 6). Everything here re-uses the model, loss and
aggregation code in fl_common.py unchanged; it only adds:

  * build_benchmark(): an in-memory version of prepare_debtcrisisfl.py
    with configurable missing-value strategy, split years and forecast
    horizon (so sensitivity / robustness runs do not need dozens of
    intermediate Excel files);
  * run_fl(): the same federated training loop as run_grid_search.py,
    but returning predicted crisis probabilities for every Validation and
    Test observation (needed for confidence intervals, significance tests
    and the prediction figure);
  * run_rf() / run_lr(): the centralized classical baselines;
  * statistical helpers: seed-level t confidence intervals, country-cluster
    bootstrap confidence intervals, paired cluster-bootstrap tests and
    exact McNemar tests.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from scipy import stats as sps
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score

import fl_common as flc

RAW_FILE = "Raw_Data_DebtCrisis.xlsx"
RAW_SHEET = "Data-raw"
LABEL_COL = "CrisisIndex"
CIRCULAR_FEATURES = ["TotalDebt%"]
NON_FEATURE_COLS = [
    "Code", "Quarter", "Year", "QuarterCode", "YrCode",
    "Member", "Member Code", "mnthcode", "yrcode2", "Type", "Facility",
    "Date Of Commitment", "month", "year3", "Expiration Date",
    "commitmentLoan", "% Of Quota", "Precautionary", "NAB Eligible",
    "Expiration Date2", "accumulatedLoans", "% Of Quota4", "Amount Drawn",
    "Amount Outstanding", "Status", "GDP (current US$)", "GDP monthly",
    "GDP (current US$) [NY.MKTP.CD]",
    "CrisisIndex1(100%quota)", "CrisisIndex2(200%quota)",
    "CrisisIndex3(TotalDebt%)", "CrisisIndex4(HighRisk)",
    "CrisisIndexTotal", "CrisisIndex",
]

IMPUTE_STRATEGIES = ["zero", "mean", "median", "zero_indicator", "locf", "iterative"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
_RAW_CACHE = {}


def load_raw(path=RAW_FILE):
    if path not in _RAW_CACHE:
        df = pd.read_excel(path, sheet_name=RAW_SHEET)
        feats = [c for c in df.columns if c not in NON_FEATURE_COLS]
        for c in feats:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["Quarter"] = df["Quarter"].astype(str).str.extract(r"(\d)").astype(int)
        df[LABEL_COL] = df[LABEL_COL].astype(int)
        df["_row"] = np.arange(len(df))
        _RAW_CACHE[path] = (df, feats)
    df, feats = _RAW_CACHE[path]
    return df.copy(), list(feats)


def build_benchmark(impute="zero", train_end=2015, val_end=2018, test_end=None,
                    horizon=0, exclude_circular=True, dedup=False, raw_path=RAW_FILE):
    """Return a dict with federated clients (Train period only), Validation
    and Test arrays plus row metadata. Mirrors prepare_debtcrisisfl.py:
    statistics are learned on Train only and applied unchanged elsewhere.

    impute:
      zero            -- fill NaN with 0 (main specification of the paper)
      mean / median   -- Train-period column mean / median
      zero_indicator  -- zero fill + one binary 'was missing' flag per feature
      locf            -- last observation carried forward within each country
                         (uses only past values of the same country, so it is
                         available locally to each client); remaining NaN -> 0
      iterative       -- multivariate IterativeImputer (BayesianRidge) fit on
                         the pooled Train period (NOT federated-compatible;
                         included only as an upper-reference sensitivity check)
    """
    df, feats = load_raw(raw_path)
    if exclude_circular:
        feats = [c for c in feats if c not in CIRCULAR_FEATURES]

    df = df.sort_values(["Code", "Year", "Quarter", "_row"]).reset_index(drop=True)

    if dedup:
        df = df.drop_duplicates(subset=["Code", "Year", "Quarter"], keep="first").reset_index(drop=True)
    future_df = None
    if horizon > 0:
        # calendar-based shift (robust to the few duplicated country-quarter
        # rows in the raw sheet): label of the same country h quarters later
        qi = df["Year"] * 4 + (df["Quarter"] - 1)
        lab = (pd.DataFrame({"Code": df["Code"], "qi": qi, "y": df[LABEL_COL]})
               .drop_duplicates(["Code", "qi"]).set_index(["Code", "qi"])["y"])
        keys = pd.MultiIndex.from_arrays([df["Code"], qi + horizon])
        df["_y_shift"] = lab.reindex(keys).values
        # rows whose target quarter lies beyond the end of the data (2022Q4):
        # kept aside for genuine ex-ante forecasts (no label available)
        future_df = df[df["_y_shift"].isna()].copy()
        df = df.dropna(subset=["_y_shift"]).copy()
        df[LABEL_COL] = df["_y_shift"].astype(int)
    # Target period (year/quarter the label refers to) for plotting
    n_lab = len(df)
    if future_df is not None and len(future_df):
        future_df[LABEL_COL] = -1
        df = pd.concat([df, future_df], ignore_index=True)
    is_future = np.r_[np.zeros(n_lab, bool), np.ones(len(df) - n_lab, bool)]
    q_index = df["Year"] * 4 + (df["Quarter"] - 1) + horizon
    df["TargetYear"] = (q_index // 4).astype(int)
    df["TargetQuarter"] = (q_index % 4 + 1).astype(int)

    miss = df[feats].isna()
    if impute == "locf":
        df[feats] = df.groupby("Code")[feats].ffill()

    train_m = (df["Year"] <= train_end).values.copy()
    val_m = ((df["Year"] > train_end) & (df["Year"] <= val_end)).values.copy()
    train_m &= ~is_future
    val_m &= ~is_future
    test_m = (df["Year"] > val_end).values & ~is_future
    if test_end is not None:
        test_m &= (df["Year"] <= test_end).values
    # With a forecast horizon, a training label must not refer to a period
    # after the end of the Train window (avoid look-ahead into Validation).
    if horizon > 0:
        train_m &= (df["TargetYear"] <= train_end).values
        val_m &= (df["TargetYear"] <= val_end).values

    X = df[feats].copy()
    if impute in ("zero", "zero_indicator", "locf"):
        X = X.fillna(0.0)
    elif impute in ("mean", "median"):
        fill = X[train_m].mean() if impute == "mean" else X[train_m].median()
        X = X.fillna(fill.fillna(0.0))
    elif impute == "iterative":
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        imp = IterativeImputer(max_iter=10, random_state=0, sample_posterior=False)
        imp.fit(X[train_m].values)
        X = pd.DataFrame(imp.transform(X.values), columns=feats, index=X.index)
    else:
        raise ValueError(impute)

    mn = X[train_m].min()
    rng = (X[train_m].max() - mn).replace(0, 1.0)
    X = (X - mn) / rng
    if impute == "zero_indicator":
        ind = miss.astype(float)
        ind.columns = [f"{c}__was_missing" for c in feats]
        X = pd.concat([X, ind], axis=1)

    Xv = X.values.astype(np.float32)
    y = df[LABEL_COL].values.astype(np.int64)
    meta = df[["Code", "Year", "Quarter", "TargetYear", "TargetQuarter"]].reset_index(drop=True)

    # Federated clients: Train period only, one per country, sorted by code
    clients = []
    tr_idx = np.where(train_m)[0]
    tr_meta = meta.iloc[tr_idx]
    for code in sorted(tr_meta["Code"].unique()):
        idx = tr_idx[tr_meta["Code"].values == code]
        # keep original spreadsheet order inside each client (as in v2 pipeline)
        idx = idx[np.argsort(df["_row"].values[idx], kind="stable")]
        clients.append({"code": code, "X": Xv[idx], "y": y[idx]})
    vi = np.where(val_m)[0]
    ti = np.where(test_m)[0]
    fi = np.where(is_future)[0]
    vi = vi[np.argsort(df["_row"].values[vi], kind="stable")]
    ti = ti[np.argsort(df["_row"].values[ti], kind="stable")]
    counts = pd.DataFrame([{"client_id": c["code"], "n_class0": int((c["y"] == 0).sum()),
                            "n_class1": int((c["y"] == 1).sum())} for c in clients])
    return {
        "features": list(X.columns), "clients": clients, "counts": counts,
        "X_val": Xv[vi], "y_val": y[vi], "meta_val": meta.iloc[vi].reset_index(drop=True),
        "X_test": Xv[ti], "y_test": y[ti], "meta_test": meta.iloc[ti].reset_index(drop=True),
        "X_future": Xv[fi], "meta_future": meta.iloc[fi].reset_index(drop=True),
        "X_train": np.concatenate([c["X"] for c in clients]),
        "y_train": np.concatenate([c["y"] for c in clients]),
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _proba(model, X, bs=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            logits = model(torch.tensor(X[i:i + bs]).to(flc.device))
            out.append(torch.softmax(logits, 1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def run_fl(bm, model_name="residualnn", algo="fednolowe", mu=0.1, gmin=1.0, gmax=2.0,
           scale_factor=3.0, seed=0, num_rounds=50, local_epochs=5, frac=(0.3, 0.4),
           batch_size=64, min_minority=8, include_all_clients=False, min_client_size=None):
    """Federated training identical to run_grid_search.run_once; returns
    Validation/Test crisis probabilities of the round selected on Validation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    # run_grid_search.py skips clients with fewer than batch_size (64) samples;
    # all clients satisfy this in the main split (64-71 samples), but shorter
    # Train windows (rolling origin) or shifted labels (horizon>0) do not, so
    # the threshold is configurable there.
    if min_client_size is None:
        min_client_size = batch_size
    clients = []
    dist = []
    for c in bm["clients"]:
        loader = DataLoader(TensorDataset(torch.tensor(c["X"]), torch.tensor(c["y"])),
                            batch_size=batch_size, shuffle=True)
        clients.append((loader, len(c["y"])))
        dist.append({int(k): int(v) for k, v in zip(*np.unique(c["y"], return_counts=True))})
    if include_all_clients:
        eligible = list(range(len(clients)))
    else:
        eligible = [i for i in range(len(clients)) if dist[i].get(1, 0) >= min_minority]
    q = [flc.client_quality_score_enhanced(dist[i]) for i in eligible]
    probs = [s / sum(q) for s in q]

    cw, _, _ = flc.compute_class_weights_federated_safe(bm["counts"], scale_factor=scale_factor)
    criterion = flc.AdaptiveFocalLoss(alpha=cw.to(flc.device), gamma_min=gmin, gamma_max=gmax)
    gm = flc.build_model(model_name, bm["X_val"].shape[1])
    yv = bm["y_val"]
    best_f1, best_state = -1.0, None
    for _ in range(num_rounds):
        f = np.random.uniform(*frac)
        n_sel = max(1, int(f * len(eligible)))
        sel = np.random.choice(eligible, size=min(n_sel, len(eligible)), p=probs, replace=False)
        cms, losses = [], []
        for idx in sel:
            lm = flc.build_model(model_name, bm["X_val"].shape[1])
            lm.load_state_dict(gm.state_dict())
            loader, size = clients[idx]
            if size < min_client_size:
                continue
            quality = q[eligible.index(idx)]
            if algo == "fedprox":
                loss = flc.train_local_fedprox(lm, gm, loader, criterion, client_quality=quality,
                                               epochs=local_epochs, proximal_mu=mu)
                if loss == float("inf"):
                    continue
                cms.append((lm.state_dict(), size, quality))
            else:
                lm, loss = flc.train_local_fednolowe(lm, loader, criterion, client_quality=quality,
                                                     epochs=local_epochs)
                if loss == float("inf"):
                    continue
                cms.append(lm)
            losses.append(loss)
        if not cms:
            continue
        gm = flc.aggregate_fedprox(gm, cms) if algo == "fedprox" else flc.aggregate_nolowe(gm, cms, losses)
        pv = _proba(gm, bm["X_val"])
        f1v = f1_score(yv, (pv >= 0.5).astype(int), average="macro", zero_division=0)
        if f1v > best_f1:
            best_f1 = f1v
            best_state = {k: v.clone() for k, v in gm.state_dict().items()}
    if best_state is not None:
        gm.load_state_dict(best_state)
    return {"val_f1": best_f1, "p_val": _proba(gm, bm["X_val"]), "p_test": _proba(gm, bm["X_test"]),
            "p_future": _proba(gm, bm["X_future"]) if len(bm["X_future"]) else np.zeros(0)}


def run_rf(bm, seed=0):
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
    rf.fit(bm["X_train"], bm["y_train"])
    return {"p_val": rf.predict_proba(bm["X_val"])[:, 1], "p_test": rf.predict_proba(bm["X_test"])[:, 1],
            "p_future": rf.predict_proba(bm["X_future"])[:, 1] if len(bm["X_future"]) else np.zeros(0)}


def run_lr(bm, seed=0):
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    lr.fit(bm["X_train"], bm["y_train"])
    return {"p_val": lr.predict_proba(bm["X_val"])[:, 1], "p_test": lr.predict_proba(bm["X_test"])[:, 1]}


# ---------------------------------------------------------------------------
# Metrics and statistics
# ---------------------------------------------------------------------------
def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return {"macro_f1": f1_score(y, yh, average="macro", zero_division=0),
            "accuracy": accuracy_score(y, yh),
            "balanced_accuracy": balanced_accuracy_score(y, yh)}


def t_ci(values, level=0.95):
    v = np.asarray(values, dtype=float)
    m = v.mean()
    if len(v) < 2:
        return m, np.nan, np.nan
    h = sps.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def cluster_bootstrap_f1(y, preds_by_seed, groups, n_boot=2000, seed=0):
    """Country-cluster bootstrap of Test macro-F1. preds_by_seed: array
    (n_seeds, n) of hard predictions. Each replicate resamples countries with
    replacement AND one training seed per replicate, so the interval reflects
    both test-sample and training-seed variability."""
    rng = np.random.RandomState(seed)
    preds_by_seed = np.atleast_2d(preds_by_seed)
    codes, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(codes))]
    out = np.empty(n_boot)
    for b in range(n_boot):
        gs = rng.randint(0, len(codes), len(codes))
        idx = np.concatenate([members[g] for g in gs])
        s = rng.randint(0, preds_by_seed.shape[0])
        out[b] = f1_score(y[idx], preds_by_seed[s, idx], average="macro", zero_division=0)
    return np.percentile(out, [2.5, 97.5]), out


def paired_cluster_bootstrap(y, pa, pb, groups, n_boot=2000, seed=0):
    """Paired country-cluster bootstrap of the macro-F1 difference A - B.
    pa, pb: (n_seeds, n) hard predictions (seeds paired by index).
    Returns observed mean difference, 95% CI and two-sided p-value."""
    rng = np.random.RandomState(seed)
    pa, pb = np.atleast_2d(pa), np.atleast_2d(pb)
    codes, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(codes))]
    obs = np.mean([f1_score(y, pa[s], average="macro") - f1_score(y, pb[s % pb.shape[0]], average="macro")
                   for s in range(pa.shape[0])])
    d = np.empty(n_boot)
    for b in range(n_boot):
        gs = rng.randint(0, len(codes), len(codes))
        idx = np.concatenate([members[g] for g in gs])
        sa = rng.randint(0, pa.shape[0])
        sb = rng.randint(0, pb.shape[0])
        d[b] = (f1_score(y[idx], pa[sa, idx], average="macro", zero_division=0)
                - f1_score(y[idx], pb[sb, idx], average="macro", zero_division=0))
    ci = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return obs, ci, min(1.0, max(p, 1.0 / n_boot))


def mcnemar_exact(y, ya, yb):
    """Exact (binomial) McNemar test on per-observation correctness."""
    ca, cb = (ya == y), (yb == y)
    n01 = int(np.sum(ca & ~cb))
    n10 = int(np.sum(~ca & cb))
    n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2 * sps.binom.cdf(min(n01, n10), n, 0.5))
    return n01, n10, p


def run_centralized_nn(bm, model_name="residualnn", seed=0, epochs=30, batch_size=64):
    """Centralized (pooled) neural baseline, identical to run_baselines.py."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr = bm["X_train"], bm["y_train"]
    loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)), batch_size=batch_size, shuffle=True)
    counts = np.array([(ytr == 0).sum(), (ytr == 1).sum()], dtype=np.float64)
    w = counts.sum() / (2.0 * counts)
    criterion = flc.AdaptiveFocalLoss(alpha=torch.tensor(w, dtype=torch.float32), gamma_min=1.0, gamma_max=3.0)
    model = flc.build_model(model_name, Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    best, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = criterion(model(xb), yb.long())
            loss.backward()
            opt.step()
        pv = _proba(model, bm["X_val"])
        f = f1_score(bm["y_val"], (pv >= 0.5).astype(int), average="macro", zero_division=0)
        if f > best:
            best, best_state = f, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return {"val_f1": best, "p_val": _proba(model, bm["X_val"]), "p_test": _proba(model, bm["X_test"])}
