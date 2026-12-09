"""
analyze_revision.py
===================
Builds the revision tables (as CSV + LaTeX snippets) and figures from the
pickles written by run_revision_experiments.py:

  results_revision/table_ci.csv          95% CIs for every main model (Table 3 in paper)
  results_revision/table_tests.csv       paired significance tests (Table 4)
  results_revision/table_impute.csv      missing-value sensitivity (Table 7)
  results_revision/table_horizon.csv     k-quarter-ahead forecasting (Table 8)
  results_revision/table_rolling.csv     rolling-origin / COVID robustness (Table 9)
  Fig2.pdf                               forecasting figure with confidence intervals
"""
import os
import pickle

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import revision_lib as rl

R = "results_revision"
SEEDS = [0, 1, 2, 3, 4]
NB = 2000
LABELS = {"residualnn/fednolowe": "ResidualNN/FedNoLoWe", "residualnn/fedprox": "ResidualNN/FedProx",
          "deepnn/fedprox": "DeepNN/FedProx", "transformernn/fedprox": "TransformerNN/FedProx",
          "rf": "Random Forest (centralized)", "lr": "Logistic Regression (centralized)",
          "central_residualnn": "ResidualNN, centralized (no FL)"}


def load(name):
    p = os.path.join(R, name + ".pkl")
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def hard(block, key, split="p_test", thr=0.5):
    return np.vstack([(block["runs"][(key, s)][split] >= thr).astype(int) for s in SEEDS
                      if (key, s) in block["runs"]])


def seed_metrics(block, key):
    y = block["info"]["y_test"]
    rows = [rl.metrics(y, block["runs"][(key, s)]["p_test"]) for s in SEEDS if (key, s) in block["runs"]]
    return pd.DataFrame(rows)


def summarize(block, keys, groups):
    y = block["info"]["y_test"]
    out = []
    for k in keys:
        if (k, 0) not in block["runs"]:
            continue
        sm = seed_metrics(block, k)
        m, lo, hi = rl.t_ci(sm["macro_f1"])
        (blo, bhi), _ = rl.cluster_bootstrap_f1(y, hard(block, k), groups, n_boot=NB)
        out.append({"model": LABELS.get(k, k), "key": k, "n_seeds": len(sm),
                    "f1_mean": m, "f1_std": sm["macro_f1"].std(ddof=1), "f1_t_lo": lo, "f1_t_hi": hi,
                    "f1_boot_lo": blo, "f1_boot_hi": bhi,
                    "acc_mean": sm["accuracy"].mean(), "acc_std": sm["accuracy"].std(ddof=1),
                    "bacc_mean": sm["balanced_accuracy"].mean(), "bacc_std": sm["balanced_accuracy"].std(ddof=1)})
    return pd.DataFrame(out)


def main_tables():
    b = load("main")
    groups = b["info"]["meta_test"]["Code"].values
    y = b["info"]["y_test"]
    keys = ["residualnn/fednolowe", "residualnn/fedprox", "deepnn/fedprox", "transformernn/fedprox",
            "rf", "lr", "central_residualnn"]
    ci = summarize(b, keys, groups)
    ci.to_csv(os.path.join(R, "table_ci.csv"), index=False)
    print(ci.round(3).to_string())

    pairs = [("residualnn/fednolowe", "residualnn/fedprox"),
             ("residualnn/fednolowe", "deepnn/fedprox"),
             ("residualnn/fedprox", "deepnn/fedprox"),
             ("deepnn/fedprox", "transformernn/fedprox"),
             ("residualnn/fednolowe", "central_residualnn"),
             ("residualnn/fednolowe", "lr"),
             ("rf", "residualnn/fednolowe")]
    rows = []
    for a, c in pairs:
        pa, pc = hard(b, a), hard(b, c)
        obs, (lo, hi), p = rl.paired_cluster_bootstrap(y, pa, pc, groups, n_boot=NB)
        fa = seed_metrics(b, a)["macro_f1"].values
        fc = seed_metrics(b, c)["macro_f1"].values
        t_p = sps.ttest_ind(fa, fc, equal_var=False).pvalue
        # exact McNemar on seed-majority-vote predictions (assumes independent observations)
        va = (pa.mean(0) >= 0.5).astype(int)
        vc = (pc.mean(0) >= 0.5).astype(int)
        n01, n10, mp = rl.mcnemar_exact(y, va, vc)
        rows.append({"A": LABELS[a], "B": LABELS[c], "delta_f1": obs, "boot_lo": lo, "boot_hi": hi,
                     "boot_p": p, "welch_p": t_p, "mcnemar_A_only": n01, "mcnemar_B_only": n10,
                     "mcnemar_p": mp})
    tests = pd.DataFrame(rows)
    # Holm correction across the family of comparisons (bootstrap p-values)
    order = np.argsort(tests["boot_p"].values)
    m = len(order)
    adj = np.empty(m)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * tests["boot_p"].values[i]))
        adj[i] = running
    tests["boot_p_holm"] = adj
    tests.to_csv(os.path.join(R, "table_tests.csv"), index=False)
    print(tests.round(4).to_string())

    # COVID split from the main predictions (no retraining)
    meta = b["info"]["meta_test"]
    rows = []
    for name, mask in [("2019 (pre-COVID)", meta["Year"].values == 2019),
                       ("2020-2022 (COVID era)", meta["Year"].values >= 2020)]:
        for k in ["rf", "lr", "residualnn/fednolowe"]:
            f = [f1_score(y[mask], (b["runs"][(k, s)]["p_test"][mask] >= 0.5).astype(int), average="macro")
                 for s in SEEDS]
            mm, lo, hi = rl.t_ci(f)
            rows.append({"setting": name, "model": LABELS[k], "f1_mean": mm, "f1_std": np.std(f, ddof=1),
                         "n_test": int(mask.sum()), "crisis_share": y[mask].mean()})
    return ci, tests, pd.DataFrame(rows)


def block_rows(block, setting, keys=("rf", "lr", "residualnn/fednolowe", "deepnn/fedprox")):
    y = block["info"]["y_test"]
    rows = []
    for k in keys:
        if (k, 0) not in block["runs"]:
            continue
        sm = seed_metrics(block, k)
        m, lo, hi = rl.t_ci(sm["macro_f1"])
        rows.append({"setting": setting, "model": LABELS[k], "f1_mean": m, "f1_std": sm["macro_f1"].std(ddof=1),
                     "f1_t_lo": lo, "f1_t_hi": hi, "bacc_mean": sm["balanced_accuracy"].mean(),
                     "n_test": len(y), "crisis_share": y.mean()})
    return rows


def impute_table(main_block):
    imp = load("impute")
    if imp is None:
        return None
    rows = block_rows(main_block, "zero (main)")
    y = main_block["info"]["y_test"]
    groups = main_block["info"]["meta_test"]["Code"].values
    for strat, blk in imp.items():
        rr = block_rows(blk, strat)
        # paired difference vs zero imputation (same test rows/order)
        for r in rr:
            k = [kk for kk, v in LABELS.items() if v == r["model"]][0]
            obs, (lo, hi), p = rl.paired_cluster_bootstrap(y, hard(blk, k), hard(main_block, k), groups, n_boot=NB)
            r.update({"delta_vs_zero": obs, "delta_lo": lo, "delta_hi": hi, "delta_p": p})
        rows += rr
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(R, "table_impute.csv"), index=False)
    print(df.round(3).to_string())
    return df


def horizon_table(main_block):
    hz = load("horizon")
    if hz is None:
        return None
    rows = block_rows(main_block, 0, keys=("rf", "lr", "residualnn/fednolowe"))
    raw, _ = rl.load_raw()
    lab = raw.drop_duplicates(["Code", "Year", "Quarter"]).set_index(["Code", "Year", "Quarter"])[rl.LABEL_COL]
    for h, blk in hz.items():
        rows += block_rows(blk, h, keys=("rf", "lr", "residualnn/fednolowe"))
        # naive persistence benchmark: predict the crisis state at t+h with the
        # (observable) crisis state at the forecast origin t
        mt = blk["info"]["meta_test"]
        cur = lab.reindex(pd.MultiIndex.from_arrays([mt["Code"], mt["Year"], mt["Quarter"]])).values
        y = blk["info"]["y_test"]
        m = rl.metrics(y, cur.astype(float))
        rows.append({"setting": h, "model": "Persistence (naive)", "f1_mean": m["macro_f1"], "f1_std": 0.0,
                     "f1_t_lo": np.nan, "f1_t_hi": np.nan, "bacc_mean": m["balanced_accuracy"],
                     "n_test": len(y), "crisis_share": y.mean()})
    df = pd.DataFrame(rows).rename(columns={"setting": "horizon"})
    df.to_csv(os.path.join(R, "table_horizon.csv"), index=False)
    hl = load("horizon_locf")
    if hl is not None:
        pd.DataFrame(block_rows(hl[4], "4 (LOCF)", keys=("rf", "lr", "residualnn/fednolowe"))).to_csv(
            os.path.join(R, "table_horizon_locf.csv"), index=False)
    print(df.round(3).to_string())
    return df


def rolling_table(main_block, covid_df):
    ro = load("rolling")
    rows = []
    if ro is not None:
        for key, blk in ro.items():
            name = "dedup (main split)" if key == "dedup" else f"Train<={key[0]}, Val {key[0]+1}-{key[1]}, Test {key[1]+1}-{key[2]}"
            rows += block_rows(blk, name, keys=("rf", "lr", "residualnn/fednolowe"))
    rows += block_rows(main_block, "Train<=2015, Val 2016-2018, Test 2019-2022 (main)",
                       keys=("rf", "lr", "residualnn/fednolowe"))
    df = pd.concat([pd.DataFrame(rows), covid_df], ignore_index=True)
    df.to_csv(os.path.join(R, "table_rolling.csv"), index=False)
    print(df.round(3).to_string())
    return df


# ---------------------------------------------------------------------------
# Figure 2: forecasting figure with confidence intervals
# ---------------------------------------------------------------------------
def platt(p_val, y_val, p):
    """Recalibrate class-weighted probabilities on the Validation period only."""
    eps = 1e-6
    lv = np.log(np.clip(p_val, eps, 1 - eps) / np.clip(1 - p_val, eps, 1))
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lv.reshape(-1, 1), y_val)
    lp = np.log(np.clip(p, eps, 1 - eps) / np.clip(1 - p, eps, 1))
    return lr.predict_proba(lp.reshape(-1, 1))[:, 1]


def quarterly_band(meta, P, y=None, n_boot=1000, seed=0):
    """Aggregate (cross-country mean) crisis probability per target quarter.
    P: (n_seeds, n). CI: country-cluster bootstrap x random seed."""
    rng = np.random.RandomState(seed)
    tq = (meta["TargetYear"].values * 4 + meta["TargetQuarter"].values - 1)
    out = []
    for q in np.unique(tq):
        idx = np.where(tq == q)[0]
        codes = meta["Code"].values[idx]
        uc, inv = np.unique(codes, return_inverse=True)
        mem = [idx[inv == g] for g in range(len(uc))]
        pm = P[:, idx].mean()
        bs = np.empty(n_boot)
        for b in range(n_boot):
            gs = rng.randint(0, len(uc), len(uc))
            ii = np.concatenate([mem[g] for g in gs])
            bs[b] = P[rng.randint(0, P.shape[0]), ii].mean()
        row = {"q": q, "pred": pm, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)}
        if y is not None:
            yy = y[idx]
            row["obs"] = yy.mean()
            lo, hi = sps.binomtest(int(yy.sum()), len(yy)).proportion_ci(method="wilson")
            row["obs_lo"], row["obs_hi"] = lo, hi
        out.append(row)
    return pd.DataFrame(out)


def figure2(horizon_df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hz = load("horizon")
    if hz is None or 4 not in hz:
        return
    key = "residualnn/fednolowe"
    variants = [("zero", hz[4], "#C8553D", "zero imputation (main)")]
    hl = load("horizon_locf")
    if hl is not None:
        variants.append(("locf", hl[4], "#3B6FB6", "LOCF imputation"))
    all_bands = {}
    for vname, blk, _, _ in variants:
        info = blk["info"]
        Pv, Pt, Pf = [], [], []
        for s in SEEDS:
            r = blk["runs"][(key, s)]
            # recalibrate each seed's probabilities on the Validation period only
            Pv.append(platt(r["p_val"], info["y_val"], r["p_val"]))
            Pt.append(platt(r["p_val"], info["y_val"], r["p_test"]))
            Pf.append(platt(r["p_val"], info["y_val"], r["p_future"]))
        Pv, Pt, Pf = map(np.vstack, (Pv, Pt, Pf))
        b = pd.concat([quarterly_band(info["meta_val"], Pv, info["y_val"]).assign(part="val"),
                       quarterly_band(info["meta_test"], Pt, info["y_test"]).assign(part="test"),
                       quarterly_band(info["meta_future"], Pf).assign(part="future")])
        all_bands[vname] = b
        b.assign(variant=vname).to_csv(os.path.join(R, f"fig2_quarterly_bands_{vname}.csv"), index=False)

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), gridspec_kw={"width_ratios": [1.0, 1.7]})

    # (a) macro-F1 by horizon
    ax = axes[0]
    colors = {"Random Forest (centralized)": "#5B8C5A", "Logistic Regression (centralized)": "#9A9A9A",
              "ResidualNN/FedNoLoWe": "#C8553D", "Persistence (naive)": "#2E2E2E"}
    offs = {"Random Forest (centralized)": -0.12, "Logistic Regression (centralized)": 0.0,
            "ResidualNN/FedNoLoWe": 0.12, "Persistence (naive)": 0.0}
    hs = sorted(horizon_df["horizon"].unique())
    for mname, g in horizon_df.groupby("model"):
        g = g.sort_values("horizon")
        x = np.array([hs.index(h) for h in g["horizon"]]) + offs[mname]
        if mname == "Persistence (naive)":
            ax.plot(x, g["f1_mean"], "s:", ms=4, lw=1.2, color=colors[mname], label="Persistence (naive)")
            continue
        yerr = np.vstack([g["f1_mean"] - g["f1_t_lo"], g["f1_t_hi"] - g["f1_mean"]])
        yerr = np.nan_to_num(yerr, nan=0.0)
        lab = mname.replace(" (centralized)", " (centralized)").replace("ResidualNN/FedNoLoWe", "ResidualNN/FedNoLoWe (FL)")
        ax.errorbar(x, g["f1_mean"], yerr=yerr, fmt="o-", ms=4, lw=1.4, capsize=3, color=colors[mname], label=lab)
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels(["0\n(nowcast)"] + [str(h) for h in hs[1:]])
    ax.set_xlabel("Forecast horizon $k$ (quarters ahead)")
    ax.set_ylabel("Test macro-F1 (mean and 95% CI over seeds)")
    ax.text(-0.14, 1.02, "A", transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.grid(axis="y", lw=0.4, alpha=0.5)

    # (b) aggregate crisis share: observed vs 4-quarter-ahead forecast
    ax = axes[1]

    def tx(q):
        return q / 4.0

    for vname, blk, col, vlabel in variants:
        b = all_bands[vname]
        for part in ["val", "test", "future"]:
            g = b[b.part == part].sort_values("q")
            xx = tx(g["q"].values)
            ax.fill_between(xx, g["lo"], g["hi"], color=col, alpha=0.18, lw=0)
            ax.plot(xx, g["pred"], color=col, lw=1.6, ls="--" if part == "future" else "-",
                    label=(f"Forecast, {vlabel}" if part == "val" else None))
    b0 = all_bands["zero"]
    obs = b0[b0.part != "future"].sort_values("q")
    for part in ["val", "test"]:
        g = obs[obs.part == part]
        ax.errorbar(tx(g["q"].values), g["obs"], yerr=np.vstack([g["obs"] - g["obs_lo"], g["obs_hi"] - g["obs"]]),
                    fmt="o", ms=3, color="black", elinewidth=0.8, capsize=2,
                    label="Observed crisis share (Wilson 95% CI)" if part == "val" else None)
    bt = b0[b0.part == "test"]
    bf = b0[b0.part == "future"]
    bv = b0[b0.part == "val"]
    ymax = max(max(b["hi"].max() for b in all_bands.values()), obs["obs_hi"].max()) * 1.18
    ax.axvspan(tx(bt["q"].min()) - 0.125, tx(bt["q"].max()) + 0.125, color="#EFEFEF", zorder=-5)
    ax.axvspan(tx(bf["q"].min()) - 0.125, tx(bf["q"].max()) + 0.125, color="#F6EFF9", zorder=-5)
    ax.text(tx(bv["q"].min()), ymax * 0.97, "Validation", fontsize=7.5, va="top")
    ax.text(tx(bt["q"].min()), ymax * 0.97, "Test", fontsize=7.5, va="top")
    ax.text(tx(bf["q"].min()) - 0.1, ymax * 0.97, "Ex-ante\n(2023, no\noutcome yet)", fontsize=7, va="top")
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Target quarter (forecast made 4 quarters earlier)")
    ax.set_ylabel("Share of country-quarters in crisis")
    ax.text(-0.08, 1.02, "B", transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.grid(axis="y", lw=0.4, alpha=0.5)
    fig.tight_layout()
    # PeerJ: vector PDF, plus PNG between 900 and 3000 px on every side, no title in the image
    fig.savefig("Fig2.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig("Fig2.png", dpi=255, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(R, "Fig2.png"), dpi=150, bbox_inches="tight", pad_inches=0.03)
    print("Saved Fig2.pdf")


if __name__ == "__main__":
    ci, tests, covid = main_tables()
    mb = load("main")
    impute_table(mb)
    hdf = horizon_table(mb)
    rolling_table(mb, covid)
    if hdf is not None:
        figure2(hdf)
