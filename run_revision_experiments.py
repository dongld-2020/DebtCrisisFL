"""
run_revision_experiments.py
===========================
Second-round revision experiments (Reviewer 4). Each stage writes a pickle
into results_revision/ so stages can be run independently:

  python run_revision_experiments.py --stage main        # Tables 2-3 re-run, saving predictions
  python run_revision_experiments.py --stage impute      # missing-value sensitivity analysis
  python run_revision_experiments.py --stage horizon     # genuine k-quarter-ahead forecasting
  python run_revision_experiments.py --stage rolling     # rolling-origin temporal robustness
  python run_revision_experiments.py --stage horizon_locf  # 4-quarter-ahead forecast with LOCF (Fig 2b)

Then: python analyze_revision.py   (tables, CIs, significance tests, Fig 2/3)

Selected hyperparameters (Table 2 of the paper) are held fixed in the
sensitivity/robustness stages, so that only the factor under study changes.
"""
import argparse
import os
import pickle
import time

import torch

import revision_lib as rl

OUT = "results_revision"
SEEDS = [0, 1, 2, 3, 4]
# Selected configurations (Table 2): gamma_max=2.0, scale_factor=3.0, mu=0.1
MAIN_FL = [("residualnn", "fednolowe"), ("residualnn", "fedprox"),
           ("deepnn", "fedprox"), ("transformernn", "fedprox")]


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".pkl"), "wb") as f:
        pickle.dump(obj, f)


def bm_info(bm):
    return {"y_val": bm["y_val"], "y_test": bm["y_test"], "meta_val": bm["meta_val"],
            "meta_test": bm["meta_test"], "meta_future": bm["meta_future"],
            "n_features": len(bm["features"])}


def run_block(bm, fl_list, seeds, tag, with_central=False, min_client_size=None):
    res = {"info": bm_info(bm), "runs": {}}
    for s in seeds:
        res["runs"][("rf", s)] = rl.run_rf(bm, s)
        res["runs"][("lr", s)] = rl.run_lr(bm, s)
        if with_central:
            res["runs"][("central_residualnn", s)] = rl.run_centralized_nn(bm, "residualnn", s)
    for (m, a) in fl_list:
        for s in seeds:
            t0 = time.time()
            r = rl.run_fl(bm, m, a, mu=0.1, gmax=2.0, scale_factor=3.0, seed=s,
                          min_client_size=min_client_size)
            res["runs"][(f"{m}/{a}", s)] = r
            met = rl.metrics(bm["y_test"], r["p_test"])
            print(f"[{tag}] {m}/{a} seed={s} valF1={r['val_f1']:.3f} testF1={met['macro_f1']:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["main", "impute", "horizon", "rolling", "horizon_locf"])
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.stage == "main":
        bm = rl.build_benchmark("zero")
        save("main", run_block(bm, MAIN_FL, SEEDS, "main", with_central=True))

    elif args.stage == "impute":
        out = {}
        for strat in ["mean", "median", "zero_indicator", "locf", "iterative"]:
            bm = rl.build_benchmark(strat)
            out[strat] = run_block(bm, [("residualnn", "fednolowe"), ("deepnn", "fedprox")], SEEDS, strat)
            save("impute", out)

    elif args.stage == "horizon":
        out = {}
        for h in [1, 2, 4, 8]:
            bm = rl.build_benchmark("zero", horizon=h)
            out[h] = run_block(bm, [("residualnn", "fednolowe")], SEEDS, f"h={h}", min_client_size=2)
            save("horizon", out)

    elif args.stage == "horizon_locf":
        # 4-quarter-ahead forecast with last-observation-carried-forward
        # imputation (used for the ex-ante panel of Fig 2, because indicator
        # publication lags leave most 2021-2022 cells missing)
        bm = rl.build_benchmark("locf", horizon=4)
        save("horizon_locf", {4: run_block(bm, [("residualnn", "fednolowe")], SEEDS, "h=4 locf",
                                           min_client_size=2)})

    elif args.stage == "rolling":
        out = {}
        for (tr, va, te) in [(2009, 2012, 2015), (2012, 2015, 2018)]:
            bm = rl.build_benchmark("zero", train_end=tr, val_end=va, test_end=te)
            out[(tr, va, te)] = run_block(bm, [("residualnn", "fednolowe")], SEEDS, f"roll{tr}", min_client_size=2)
            save("rolling", out)
        # data-quality check: drop the 102 duplicated country-quarter rows
        bm = rl.build_benchmark("zero", dedup=True)
        out["dedup"] = run_block(bm, [("residualnn", "fednolowe")], SEEDS, "dedup")
        save("rolling", out)


if __name__ == "__main__":
    main()
