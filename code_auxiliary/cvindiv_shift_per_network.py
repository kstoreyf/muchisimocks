#!/usr/bin/env python3
"""Audit (2026-12-08): is the pipeline shift at the SHAMe point a property of particular networks or of the data?

On the 1000 CV-indiv mocks (our forward model at the SHAMe truth, independent ICs), the full-combo K=3 posterior
means of sigma8*b1 sit -0.86 <std> low and the means scatter only ~0.38x the posterior std. Here, per network
(each ensemble member of each fiducial combo, plus any extra networks with cvindiv outputs), on the finished mocks:
  shift      = <(mean - truth)/std>          (b1*sigma8 in network coordinates, physical sigma8, b1, Omega_c)
  scatter    = std(mean)/<std>                (~1 for a calibrated, likelihood-dominated posterior)
  frac68     = fraction of mocks with truth inside the central 68% interval
Partial (in-progress) outputs are used; NaN mocks are skipped.
  sbatch --job-name=cvindiv_shift_per_net jobs/job_cvindiv_shift_per_network.s
"""
import glob
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import compute_paper_quantities as cpq  # noqa: E402  (sets the v2 env vars)
import ensemble_kmax_utils as eku  # noqa: E402
import utils_inference  # noqa: E402

DIR_SBI = Path(cpq.os.environ["MUCHISIMOCKS_RESULTS"]) / "results_sbi"
TAG_CV = "_cvshamev2_p0_n1000_biasshame0.00022_noisebest_p0_n1_noisefly"


def truths():
    t = cpq._true_values_cv_mean()
    t.update(cpq._true_values_shame_bias("_nbar0.00022", ["b2", "bs2"]))
    t["sigma8_cold_x_b1"] = t["sigma8_cold"] * t["b1"]
    return t


def summarize(fn, names, t):
    s = np.load(fn, mmap_mode="r")
    ok = np.isfinite(s).all(axis=(0, 2))
    s = np.asarray(s[:, ok, :])
    if s.shape[1] < 20:
        return None
    rng = np.random.default_rng(0)
    s = s[rng.choice(s.shape[0], min(2000, s.shape[0]), replace=False)]
    su, nu = utils_inference.unreparameterize_theta(s, names)
    nu = [str(n) for n in nu]
    out = {"n": s.shape[1]}
    for pn in ("sigma8_cold_x_b1", "sigma8_cold", "b1", "omega_cold", "b2"):
        x = s[:, :, names.index(pn)] if pn in names else su[:, :, nu.index(pn)]
        mu, sd = x.mean(0), x.std(0, ddof=1)
        lo, hi = np.percentile(x, 16, 0), np.percentile(x, 84, 0)
        out[pn] = ((mu - t[pn]) / sd).mean(), mu.std(ddof=1) / sd.mean(), np.mean((lo <= t[pn]) & (t[pn] <= hi))
    return out


def main():
    t = truths()
    rows = []
    # every network dir with a CV-indiv output (final or in-progress), fiducial bx32/ntrain10000 only
    fns = sorted(set(glob.glob(str(DIR_SBI / "sbi_*bx32_ntrain10000*" / f"samples_test_muchisimocks_*{TAG_CV}_pred.npy"))
                     + glob.glob(str(DIR_SBI / "sbi_*bx32_ntrain10000*" / f"samples_test_muchisimocks_*{TAG_CV}_pred_inprogress.npy"))))
    fid_dirs = {}
    for combo, (stats, mask) in cpq.COMBO_CONFIG.items():
        eku.set_ensemble_scheme("top3_settings")
        for nth in range(eku.N_ENSEMBLE_K):
            fid_dirs[eku.model_dir(stats, mask, nth).name] = f"{combo} member {nth}"
    for fn in fns:
        d = Path(fn).parent
        if fn.endswith("_pred.npy") and Path(fn.replace("_pred.npy", "_pred_inprogress.npy")).exists():
            continue  # prefer in-progress only when no final; skip duplicate
        names = [str(n) for n in np.loadtxt(d / "param_names.txt", dtype=str)]
        r = summarize(fn, names, t)
        if r is None:
            continue
        lab = fid_dirs.get(d.name, "other")
        short = d.name.replace("sbi_muchisimocks_", "").replace(
            "_p5_n10000_biasnoisenestv2_p9_n320000_noisefly_rp_bx32_ntrain10000", "")
        rows.append((lab, short, "inprog" if "inprogress" in fn else "final", r))
    print(f"truth: " + ", ".join(f"{k}={v:.4g}" for k, v in t.items()))
    print(f"{'role':24s} {'network':62s} {'kind':6s} {'n':>5s} | shift / scatter / frac68 for: "
          f"s8*b1 | s8 | b1 | Om_c | b2")
    for lab, short, kind, r in sorted(rows, key=lambda x: (x[0] == "other", x[0], x[1])):
        cols = " | ".join(f"{r[p][0]:+.2f} {r[p][1]:.2f} {r[p][2]:.2f}"
                          for p in ("sigma8_cold_x_b1", "sigma8_cold", "b1", "omega_cold", "b2"))
        print(f"{lab:24s} {short[:62]:62s} {kind:6s} {r['n']:5d} | {cols}")


if __name__ == "__main__":
    main()
