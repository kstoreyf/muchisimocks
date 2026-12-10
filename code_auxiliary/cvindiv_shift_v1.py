#!/usr/bin/env python3
"""Audit (2026-12-08): v1 CV-indiv shifts at the SHAMe point, for comparison with v2 (cvindiv_shift_per_network.py).

v1 per-mock outputs: results/results_sbi/sbi_*rand30*/samples_test_muchisimocks_*_shame_p0_n1000_biasshame_noisebest_p0_n1_noise_unit_shame_p0_n1000_pred.npy
Same summary: shift <(mean-truth)/std>, scatter std(mean)/<std>, frac68, for s8*b1 (network coords), s8, b1, Om_c.
  sbatch --job-name=cvindiv_shift_v1 jobs/job_cvindiv_shift_v1.s
"""
import glob
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import utils_inference  # noqa: E402

DIR = Path("/scratch/kstoreyf/muchisimocks/results/results_sbi")
T = {"omega_cold": 0.3089, "sigma8_cold": 0.8159, "b1": 0.47410742}
T["sigma8_cold_x_b1"] = T["sigma8_cold"] * T["b1"]
PARS = ("sigma8_cold_x_b1", "sigma8_cold", "b1", "omega_cold")

fns = sorted(f for f in glob.glob(str(DIR / "sbi_*bx32_ntrain10000*" /
             "samples_test_muchisimocks_*_shame_p0_n1000_biasshame_noisebest_p0_n1_noise_unit_shame_p0_n1000_pred.npy")))
print(f"{'network':80s} n | shift scatter frac68 for " + " | ".join(PARS))
for fn in fns:
    d = Path(fn).parent
    s = np.load(fn, mmap_mode="r")
    s = np.asarray(s[np.sort(np.random.default_rng(0).choice(s.shape[0], 2000, replace=False))])
    ok = np.isfinite(s).all(axis=(0, 2))
    s = s[:, ok]
    names = [str(n) for n in np.loadtxt(d / "param_names.txt", dtype=str)]
    su, nu = utils_inference.unreparameterize_theta(s, names)
    nu = [str(n) for n in nu]
    cols = []
    for pn in PARS:
        x = s[:, :, names.index(pn)] if pn in names else su[:, :, nu.index(pn)]
        mu, sd = x.mean(0), x.std(0, ddof=1)
        lo, hi = np.percentile(x, 16, 0), np.percentile(x, 84, 0)
        cols.append(f"{((mu-T[pn])/sd).mean():+.2f} {mu.std(ddof=1)/sd.mean():.2f} {np.mean((lo<=T[pn])&(T[pn]<=hi)):.2f}")
    short = d.name.replace("sbi_muchisimocks_", "").replace("_p5_n10000_biasnoisenest_p9_n320000_noise_unit_p5_n10000_rp_bx32_ntrain10000", "")
    print(f"{short:80s} {s.shape[1]} | " + " | ".join(cols))
