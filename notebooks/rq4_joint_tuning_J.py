"""RQ4, Workflow B: joint tuning of (q, h) on neighbourhood preservation J(q, h), then the same one-time test.

Same candidate grid as Workflow A (rq4_joint_tuning.py, extras included), same splits, same fits.
Only the validation criterion changes: for each split the fitted map embeds the 2,000 CLEAN, UPRIGHT
validation digits (no forms, no rotation, no noise) and

    J_s(q, h) = sum_K R_NX(K) / K  /  sum_K 1 / K,     R_NX out of sample vs the 2,000 training digits
                (nldr.metrics.rnx_curve_oos + auc_log, K = 1 .. n-1)

J(q, h) = mean over the 5 splits, SE = sd / sqrt(5). Selection (one-standard-error rule): keep every
(q, h) with J >= J(best) - SE(best), take the smallest q (ties: largest J). The selected pair is then
tested exactly like Workflow A (same detector, same test forms, AE averaged over 3 seeds).

    python notebooks/rq4_joint_tuning_J.py                  # validation fits (resumable)
    python notebooks/rq4_joint_tuning_J.py --select         # tables + selected.csv
    python notebooks/rq4_joint_tuning_J.py --test           # one-time test of selected.csv
    python notebooks/rq4_joint_tuning_J.py --summarize-test # test tables
"""
from __future__ import annotations

import json, sys, time, shutil
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq4_joint_tuning as A                                   # noqa: E402
from nldr.metrics import rnx_curve_oos, auc_log                 # noqa: E402

OUT = A.ROOT / "results" / "rq4_joint_tuning_J"
CACHE = OUT / "cache"
TEST_CACHE = OUT / "cache_test"
METHODS = ("pca", "kpca", "le", "ae", "umap")
TOL_RULE = "1SE"

# Workflow B's own edge extensions (edge rule applied to B's selection), merged into A's grid for B only.
for _m, _e in (json.loads((OUT / "extra_candidates.json").read_text()) if (OUT / "extra_candidates.json").exists() else {}).items():
    _a = A.EXTRA.setdefault(_m, {"q": [], "configs": []})
    _a["q"] = sorted(set(_a.get("q", [])) | set(_e.get("q", [])))
    _a["configs"] = _a.get("configs", []) + [c for c in _e.get("configs", []) if c not in _a.get("configs", [])]


def cache_file(s, method, c, qfit):
    return CACHE / method / f"split{s}_{A.tag(c)}_qfit{qfit}.npz"


def jobs(methods=METHODS):
    return [(m, s, c, qf) for m in methods for s in A.SPLITS for c, _, qf in A.candidates(m)
            if not cache_file(s, m, c, qf).exists()]


def run_job(method, s, c, qf, log=print):
    served = next(sv for cc, sv, q in A.candidates(method) if cc == c and q == qf)
    (CACHE / method).mkdir(parents=True, exist_ok=True)
    t0 = time.time(); D = A.data(); sp = D["splits"][s]
    Xtr, _ = A.render(D["X"][sp.tr], 0.); Xva, _ = A.render(D["X"][sp.val], 0.)
    f = cache_file(s, method, c, qf)
    try:
        mdl = A.fit(method, c, qf, Xtr, Xva)
    except Exception as err:
        log(f"split {s} {method} {A.tag(c)} q={qf}: FIT FAILED {type(err).__name__}: {err}")
        np.savez_compressed(f, failed=str(err)); return
    Ytr, Yva = np.asarray(mdl.Y), np.asarray(mdl.transform(Xva))
    out = {}
    for q in served:
        out[f"q{q}"] = auc_log(rnx_curve_oos(Xtr, Ytr[:, :q], Xva, Yva[:, :q]))
    tmp = f.with_suffix(".tmp.npz"); np.savez_compressed(tmp, **out); tmp.rename(f)
    log(f"split {s} {method} {A.tag(c)} q={qf}: {time.time() - t0:.0f}s")


def _worker(job):
    import os
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    run_job(*job, log=lambda m: print(m, flush=True))


def run_all(methods=METHODS, n_workers=None):
    import os, multiprocessing as mp
    todo = jobs(methods)
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(todo)} fits to run on {n_workers} workers", flush=True)
    if not todo: return
    with mp.get_context("spawn").Pool(n_workers, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(_worker, todo): pass


# ---------------------------------------------------------------------------- tables and selection
def load():
    import pandas as pd
    rows = []
    for m in METHODS:
        for c, served, qf in A.candidates(m):
            for s in A.SPLITS:
                f = cache_file(s, m, c, qf)
                if not f.exists(): continue
                z = np.load(f)
                for q in served:
                    J = np.nan if "failed" in z.files else float(z[f"q{q}"])
                    rows.append(dict(method=m, config=A.tag(c), params=json.dumps(c), q=q, split=s, J=J))
    return pd.DataFrame(rows)


def select_all():
    import pandas as pd
    t = load(); t.to_csv(OUT / "validation_by_split.csv", index=False)
    g = t.groupby(["method", "config", "params", "q"]).J.agg(["mean", "std", "count"]).reset_index()
    g = g.rename(columns={"mean": "J", "std": "sd", "count": "n"})
    g["SE"] = g.sd / np.sqrt(g.n); g["complete"] = (g.n == len(A.SPLITS)) & g.J.notna()
    g.sort_values(["method", "J"], ascending=[True, False]).to_csv(OUT / "validation_summary.csv", index=False)
    sel, edges = [], {}
    for m in METHODS:
        d = g[(g.method == m) & g.complete]
        if d.empty: continue
        best = d.loc[d.J.idxmax()]
        ok = d[d.J >= best.J - best.SE]
        win = ok.sort_values(["q", "J"], ascending=[True, False]).iloc[0]
        qs = sorted(d.q.unique()); flags = []
        for lab, r in (("selected", win), ("best", best)):
            if r.q in (qs[0], qs[-1]) and r.q != 2: flags.append(f"{lab} q={r.q} on q edge")
        sel.append(dict(method=m, selected_config=win.config, selected_q=int(win.q), selected_J=round(win.J, 4),
                        selected_SE=round(win.SE, 4), best_config=best.config, best_q=int(best.q),
                        best_J=round(best.J, 4), best_SE=round(best.SE, 4), threshold=round(best.J - best.SE, 4),
                        n_within=len(ok), edge_flags="; ".join(flags)))
    s = pd.DataFrame(sel).set_index("method"); s.to_csv(OUT / "selected.csv"); return s


# ---------------------------------------------------------------------------- one-time test (as in A)
def selected():
    import pandas as pd
    sel = pd.read_csv(OUT / "selected.csv").set_index("method")
    return {m: (next(c for c, sv, qf in A.candidates(m) if A.tag(c) == r.selected_config and int(r.selected_q) in sv),
                int(r.selected_q)) for m, r in sel.iterrows()}


# Workflow A's test code, pointed at B's selection and cache. Patched at import, so spawned workers see it too.
A.selected = selected
A.TEST_CACHE = TEST_CACHE


def reuse_A_tests():
    """If B selects exactly A's (config, q) for a method, A's test fits are identical: copy them."""
    import pandas as pd
    a = pd.read_csv(A.OUT / "selected.csv").set_index("method"); b = pd.read_csv(OUT / "selected.csv").set_index("method")
    TEST_CACHE.mkdir(parents=True, exist_ok=True); same = []
    for m in b.index:
        if m in a.index and a.loc[m, "selected_config"] == b.loc[m, "selected_config"] and int(a.loc[m, "selected_q"]) == int(b.loc[m, "selected_q"]):
            for f in (A.OUT / "cache_test").glob(f"split*_{m}_seed*.npz"):
                if not (TEST_CACHE / f.name).exists(): shutil.copy2(f, TEST_CACHE / f.name)
            same.append(m)
    print("reused Workflow A test fits for:", same or "none", flush=True)


def _test_worker(job):
    import os
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    A.run_test_job(*job, log=lambda m: print(m, flush=True))      # this module is imported, so the patch holds


def run_test(methods=METHODS, n_workers=None):
    import os, multiprocessing as mp
    todo = A.test_jobs(methods)
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
    print(f"{len(todo)} test fits to run on {n_workers} workers", flush=True)
    if not todo: return
    with mp.get_context("spawn").Pool(n_workers, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(_test_worker, todo): pass


def summarize_test():
    te = A.load_test(); te.to_csv(OUT / "test_by_split.csv", index=False)
    cols = ["angle_error", "acc_uncorrected", "acc_corrected", "acc_true_angle", "on_edge"]
    per = te.groupby(["method", "sigma", "split"])[cols].mean().reset_index()          # AE: mean of 3 seeds
    summ = per.groupby(["method", "sigma"])[cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]; summ = summ.reset_index().round(4)
    summ.to_csv(OUT / "test_summary.csv", index=False); return summ


if __name__ == "__main__":
    args = sys.argv[1:]; nw = None
    if "--workers" in args:
        i = args.index("--workers"); nw = int(args[i + 1]); del args[i:i + 2]
    OUT.mkdir(parents=True, exist_ok=True)
    if "--select" in args:
        import pandas as pd; pd.set_option("display.width", 250)
        print(select_all().to_string())
    elif "--test" in args:
        args.remove("--test"); reuse_A_tests(); run_test(tuple(args) or METHODS, nw)
    elif "--summarize-test" in args:
        import pandas as pd; pd.set_option("display.width", 250)
        print(summarize_test().to_string(index=False))
    else:
        run_all(tuple(args) or METHODS, nw)
