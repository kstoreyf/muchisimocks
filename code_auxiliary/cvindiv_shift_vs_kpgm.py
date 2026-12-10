#!/usr/bin/env python3
"""Audit (2026-12-08): kpgm dependence of the CV-indiv b1 / b1*s8 shift at the SHAMe point.

Absolute offset <mean> - truth and mean posterior std vs kpgm: does the offset grow, or only the width shrink?
v1: P+P_gm networks at kp0.35, kpgm 0.1..0.37 (best-rand30, seed 0). v2: P+P_gm and full combo at kpgm0.24 and 0.37,
per network and as K=3 ensembles (fiducial / same hparams retrained at 0.24 / kpgm0.24-sweep hparams; 2026-12-09).
  sbatch --job-name=cvindiv_shift_kpgm jobs/job_cvindiv_shift_vs_kpgm.s
"""
import glob
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import utils_inference  # noqa: E402

T = {"omega_cold": 0.3089, "sigma8_cold": 0.8159, "b1": 0.47410742}
T["sigma8_cold_x_b1"] = T["sigma8_cold"] * T["b1"]
PARS = ("b1", "sigma8_cold_x_b1", "sigma8_cold")
V1 = "/scratch/kstoreyf/muchisimocks/results/results_sbi/sbi_muchisimocks_pk_pgm_kp0.35_kpgm*_p5_n10000_biasnoisenest_p9_n320000_noise_unit_p5_n10000_rp_bx32_ntrain10000_best-rand30/samples_test_*_shame_p0_n1000_biasshame_noisebest_p0_n1_noise_unit_shame_p0_n1000_pred.npy"
V2 = "/scratch/kstoreyf/muchisimocks/results_v2/results_sbi/sbi_muchisimocks_pk_pgm*kpgm*_p5_n10000_biasnoisenestv2_p9_n320000_noisefly_rp_bx32_ntrain10000_best-rand16*/samples_test_*_cvshamev2_p0_n1000_biasshame0.00022_noisebest_p0_n1_noisefly_pred*.npy"


def row(fn):
    d = Path(fn).parent
    s = np.load(fn, mmap_mode="r")
    s = np.asarray(s[np.sort(np.random.default_rng(0).choice(s.shape[0], 2000, replace=False))])
    s = s[:, np.isfinite(s).all(axis=(0, 2))]
    names = [str(n) for n in np.loadtxt(d / "param_names.txt", dtype=str)]
    su, nu = utils_inference.unreparameterize_theta(s, names)
    nu = [str(n) for n in nu]
    out = []
    for pn in PARS:
        x = s[:, :, names.index(pn)] if pn in names else su[:, :, nu.index(pn)]
        mu, sd = x.mean(0), x.std(0, ddof=1)
        out.append(f"{mu.mean()-T[pn]:+.4f} {sd.mean():.4f} {((mu-T[pn])/sd).mean():+.2f}")
    return s.shape[1], " | ".join(out)


def load_phys(fn, n_draw=2000):
    """(draws, mocks) arrays of PARS for one member, physical parameters (2000 draws, seed 0)."""
    d = Path(fn).parent
    s = np.load(fn, mmap_mode="r")
    s = np.asarray(s[np.sort(np.random.default_rng(0).choice(s.shape[0], n_draw, replace=False))])
    names = [str(n) for n in np.loadtxt(d / "param_names.txt", dtype=str)]
    su, nu = utils_inference.unreparameterize_theta(s, names)
    nu = [str(n) for n in nu]
    return {pn: (s[:, :, names.index(pn)] if pn in names else su[:, :, nu.index(pn)]) for pn in PARS}


# K=3 ensembles (equal-weight mixture of the members' draws, per mock), added 2026-12-09 for the kpgm0.24 test
# (make_cvindiv_kpgm024_rand16.py): fiducial kpgm0.37 vs kpgm0.24 with the same (newhp) or the kpgm0.24-sweep
# (oldhp) hyperparameters. Shift = <(mean - truth)/std> over mocks, as in shame_b1s8_offset_check.py.
DIR2 = "/scratch/kstoreyf/muchisimocks/results_v2/results_sbi"
TRAIN2 = "_p5_n10000_biasnoisenestv2_p9_n320000_noisefly_rp_bx32_ntrain10000"
TEST2 = "_cvshamev2_p0_n1000_biasshame0.00022_noisebest_p0_n1_noisefly_pred.npy"
ENSEMBLES = []
for combo, masks in (("pk_pgm", "_kp0.37_kpgm{k}"), ("pk_pgm_bispec", "_kp0.37_kpgm{k}_kb0.24")):
    for lab, k, best in (("kpgm0.37 fiducial", "0.37", "_best-rand16-topkpgm0.37"),
                         ("kpgm0.24 newhp", "0.24", "_best-rand16-topkpgm0.37"),
                         ("kpgm0.24 oldhp", "0.24", "_best-rand16")):
        m = masks.format(k=k)
        ENSEMBLES.append((f"{combo:14s} {lab}", [
            f"{DIR2}/sbi_muchisimocks_{combo}{m}{TRAIN2}{best}{nb}/samples_test_muchisimocks_{combo}{m}{TEST2}"
            for nb in ("", "_nbest1", "_nbest2")]))


def ensemble_table():
    print(f"\n=== K=3 ensembles: (<mean>-truth, <std>, shift/std, frac truth in 68%) for " + " | ".join(PARS))
    for lab, fns in ENSEMBLES:
        missing = [f for f in fns if not Path(f).is_file()]
        if missing:
            print(f"{lab}: missing {len(missing)} member(s), e.g. {Path(missing[0]).parent.name}")
            continue
        mem = [load_phys(f) for f in fns]
        n = min(m[PARS[0]].shape[1] for m in mem)
        out = []
        for pn in PARS:
            x = np.concatenate([m[pn][:, :n] for m in mem], axis=0)
            ok = np.isfinite(x).all(axis=0)
            x = x[:, ok]
            mu, sd = x.mean(0), x.std(0, ddof=1)
            lo, hi = np.percentile(x, [16, 84], axis=0)
            frac = np.mean((T[pn] >= lo) & (T[pn] <= hi))
            out.append(f"{mu.mean()-T[pn]:+.4f} {sd.mean():.4f} {((mu-T[pn])/sd).mean():+.2f} {frac:.2f}")
        print(f"{lab}  n={n:4d} | " + " | ".join(out))


print(f"{'network':70s} n | (<mean>-truth, <std>, shift/std) for " + " | ".join(PARS))
for lab, pat in (("v1", V1), ("v2", V2)):
    fns = sorted(glob.glob(pat), key=lambda f: float(re.search(r"kpgm([0-9.]+?)_", f).group(1)))
    for fn in fns:
        n, r = row(fn)
        name = Path(fn).parent.name.replace("sbi_muchisimocks_", "")[:60]
        print(f"{lab} {name:67s} {n:4d} | {r}")
ensemble_table()
