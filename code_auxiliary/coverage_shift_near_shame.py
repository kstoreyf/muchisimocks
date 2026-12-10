#!/usr/bin/env python3
"""Audit (2026-12-08): does the CV-indiv pipeline shift at the SHAMe point also appear on coverage mocks near it?

CV-indiv (1000 Gaussian-IC mocks at SHAMe truth) shows stats-dependent shifts <(mean-truth)/std> (e.g. P+B
b1*s8 ~+2, s8 ~-2.5; full s8*b1 ~-0.9). If coverage mocks (training-like generation, independent pipeline run)
located near the SHAMe parameters show the same shifts, the shift is a property of the posterior at that point
(prior volume / degeneracies), not a CV-data bug. Per fiducial network (top3_settings members):
  global shift over all coverage mocks, shift for nearest-N to SHAMe in (Om_c, s8, b1) and in all params with truth,
  and a linear-regression prediction of the shift at the SHAMe point.
  sbatch --job-name=cov_shift_near_shame jobs/job_coverage_shift_near_shame.s
"""
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import compute_paper_quantities as cpq  # noqa: E402
import data_loader  # noqa: E402
import ensemble_kmax_utils as eku  # noqa: E402
import utils_inference  # noqa: E402
import utils_model  # noqa: E402

PARS = ("sigma8_cold_x_b1", "sigma8_cold", "b1", "omega_cold", "b2")


def main():
    cosmo_vary, bias_vary, param_vary = cpq._training_param_names()
    theta = np.asarray(data_loader.load_theta_test(
        cpq.TAG_PARAMS_TEST_COV, cpq.TAG_BIASPARAMS_TEST_COV,
        cosmo_param_names_vary=cosmo_vary, bias_param_names_vary=bias_vary), dtype=float)
    names_t = list(param_vary)
    truth = dict(utils_model.cosmo_dict_shame)
    truth.update(utils_model.bias_dict_shame[data_loader._tag_mock_shame_for_bias("_nbar0.00022")])
    import pandas as pd
    noise = pd.read_csv(REPO / "data/params/params_fixed_biasshame0.00022_noisebest_p0_n1.txt").iloc[0].to_dict()
    for k, v in noise.items():
        if k.startswith("An"):
            truth[k] = float(v)  # noise params of the CV set (noisebest)
    th_s = np.array([truth.get(pn, np.nan) for pn in names_t])
    print("SHAMe/CV truth percentile in coverage set: " + ", ".join(
        f"{pn} {100*(theta[:, i] < th_s[i]).mean():.0f}%" for i, pn in enumerate(names_t)))
    tcol = {pn: theta[:, names_t.index(pn)] for pn in names_t}
    tcol["sigma8_cold_x_b1"] = tcol["sigma8_cold"] * tcol["b1"]
    tsh = {pn: truth.get(pn, np.nan) for pn in names_t}
    tsh["sigma8_cold_x_b1"] = tsh["sigma8_cold"] * tsh["b1"]
    scale = theta.std(0)

    def dist(pns):
        idx = [names_t.index(p) for p in pns]
        return np.sqrt((((theta[:, idx] - th_s[idx]) / scale[idx]) ** 2).sum(1))
    d3 = dist(["omega_cold", "sigma8_cold", "b1"])
    dall = dist([p for p in names_t if np.isfinite(th_s[names_t.index(p)])])
    print("truth SHAMe: " + ", ".join(f"{p}={tsh[p]:.4g}" for p in PARS))
    eku.set_ensemble_scheme("top3_settings")
    for combo, (stats, mask) in cpq.COMBO_CONFIG.items():
        for nth in range(eku.N_ENSEMBLE_K):
            d = eku.model_dir(stats, mask, nth)
            fns = sorted(d.glob(f"samples_test_muchisimocks_*{cpq.TAG_PARAMS_TEST_COV}*_pred.npy"), key=lambda f: ("inner" in f.name) + 2 * ("outer" in f.name))
            if not fns:
                print(f"{combo} m{nth}: no coverage samples in {d.name}"); continue
            s = np.load(fns[0], mmap_mode="r")
            rng = np.random.default_rng(0)
            s = np.asarray(s[np.sort(rng.choice(s.shape[0], min(2000, s.shape[0]), replace=False))])
            n = s.shape[1]
            m = re.search(r"_(inner|outer)(\d+)_pred\.npy$", fns[0].name)
            if m:
                rows = np.load(REPO / f"data/params/idxs_obs{cpq.TAG_PARAMS_TEST_COV}_{m.group(1)}{m.group(2)}.npy")
            else:
                rows = np.arange(n)
            assert rows.size == n, (rows.size, n)
            names = [str(x) for x in np.loadtxt(d / "param_names.txt", dtype=str)]
            su, nu = utils_inference.unreparameterize_theta(s, names)
            nu = [str(x) for x in nu]
            print(f"\n{combo} member {nth}  ({d.name[-40:]}, {fns[0].name[-30:]}, n={n})")
            for pn in PARS:
                x = s[:, :, names.index(pn)] if pn in names else su[:, :, nu.index(pn)]
                z = (x.mean(0) - tcol[pn][rows]) / x.std(0, ddof=1)
                out = [f"all {z.mean():+.2f}"]
                for lab, dd in (("near3", d3[rows]), ("nearAll", dall[rows])):
                    o = np.argsort(dd)
                    out += [f"{lab}{k} {z[o[:k]].mean():+.2f}±{z[o[:k]].std()/np.sqrt(k):.2f}" for k in (30, 100)]
                X = np.column_stack([np.ones(n)] + [(theta[rows, i] - th_s[i]) / scale[i]
                                                    for i in range(len(names_t)) if np.isfinite(th_s[i])])
                beta, *_ = np.linalg.lstsq(X, z, rcond=None)
                out.append(f"linreg@SHAMe {beta[0]:+.2f}")
                print(f"  {pn:17s} " + "  ".join(out))


if __name__ == "__main__":
    main()
