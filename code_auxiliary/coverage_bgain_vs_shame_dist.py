#!/usr/bin/env python3
"""Is the bispectrum gain over P+P_gm (σ8, b1, Ω_c) on the coverage set cosmology-dependent?

Paper numbers (2026-12-08): averaged over the 1000 coverage mocks, P+P_gm+B vs P+P_gm gives +33% on σ8, but at the
SHAMe cosmology (CV mean / SHAMe OOD) only +5-21%. Here: per-mock K=3 ensemble widths for both combos on the
coverage set (same loader as compute_paper_quantities.py), then the gain for mocks nearest the SHAMe point in
(i) (Ω_c, σ8), (ii) (Ω_c, σ8, b1), (iii) all 14 parameters, plus per-parameter Spearman correlations of the gain,
and mean-of-ratios vs median vs ratio-of-means (noisy per-mock ratios bias the mean up).

Heavy (loads coverage chains): sbatch --job-name=cov_bgain_shame_dist jobs/job_coverage_bgain_vs_shame_dist.s
Writes <results_v2>/paper_checks/coverage_bgain_vs_shame_dist.npz (re-analysis without reloading: --from-npz).
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import compute_paper_quantities as cpq  # noqa: E402  (sets the v2 env vars)
import data_loader  # noqa: E402
import utils_model  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

FN_OUT = Path(cpq.os.environ["MUCHISIMOCKS_RESULTS"]) / "paper_checks" / "coverage_bgain_vs_shame_dist.npz"
PARAMS_ERR = ["omega_cold", "sigma8_cold", "b1"]
COMBOS = ("pk_pgm", "pk_pgm_b")
N_NEAR = (50, 100, 200)


def load():
    errs = {c: cpq._posterior_errs_per_obs_ensemble(c, test_mode="coverage", param_names=PARAMS_ERR)
            for c in COMBOS}
    cosmo_vary, bias_vary, param_vary = cpq._training_param_names()
    theta = np.asarray(data_loader.load_theta_test(
        cpq.TAG_PARAMS_TEST_COV, cpq.TAG_BIASPARAMS_TEST_COV,
        cosmo_param_names_vary=cosmo_vary, bias_param_names_vary=bias_vary), dtype=float)
    truth = dict(utils_model.cosmo_dict_shame)
    truth.update(utils_model.bias_dict_shame[data_loader._tag_mock_shame_for_bias("_nbar0.00022")])
    theta_shame = np.array([truth.get(pn, np.nan) for pn in param_vary], dtype=float)  # no noise-param truth
    FN_OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(FN_OUT, theta=theta, theta_shame=theta_shame, param_names=np.array(param_vary),
             **{f"err_{c}_{pn}": errs[c][pn] for c in COMBOS for pn in PARAMS_ERR})
    print(f"wrote {FN_OUT}")


def summarize(gain_ratio, label):
    g = gain_ratio
    return (f"{label:34s} n={g.size:4d}  mean(ratio-1)={100*(g.mean()-1):6.1f}%  "
            f"median={100*(np.median(g)-1):6.1f}%")


def analyze():
    d = np.load(FN_OUT)
    theta, theta_shame, names = d["theta"], d["theta_shame"], [str(n) for n in d["param_names"]]
    n = min(d[f"err_{c}_{pn}"].shape[0] for c in COMBOS for pn in PARAMS_ERR)
    theta = theta[:n]
    scale = theta.std(axis=0)
    print(f"SHAMe (fid n̄) truth: " + ", ".join(f"{pn}={v:.3g}" for pn, v in zip(names, theta_shame)))
    pct_rank = [(theta[:, i] < theta_shame[i]).mean() for i in range(len(names))]
    print("SHAMe percentile within coverage set: " + ", ".join(f"{pn} {100*p:.0f}%" for pn, p in zip(names, pct_rank)))

    def dist(pns):
        idx = [names.index(p) for p in pns]
        return np.sqrt((((theta[:, idx] - theta_shame[idx]) / scale[idx]) ** 2).sum(axis=1))

    subsets = {"(Om_c, s8)": dist(["omega_cold", "sigma8_cold"]),
               "(Om_c, s8, b1)": dist(["omega_cold", "sigma8_cold", "b1"]),
               "all params w/ truth": dist([pn for pn, v in zip(names, theta_shame) if np.isfinite(v)])}
    for pn in PARAMS_ERR:
        e_ref, e_new = d[f"err_pk_pgm_{pn}"][:n], d[f"err_pk_pgm_b_{pn}"][:n]
        g = e_ref / e_new
        print(f"\n=== {pn}: gain of P+Pgm+B over P+Pgm (err_ref/err_new) ===")
        print(summarize(g, "all coverage"))
        print(f"{'':34s} ratio of mean errs = {100*(e_ref.mean()/e_new.mean()-1):6.1f}%  "
              f"(mean err P+Pgm {e_ref.mean():.4g}, P+Pgm+B {e_new.mean():.4g})")
        for lab, dd in subsets.items():
            order = np.argsort(dd)
            for k in N_NEAR:
                sel = order[:k]
                print(summarize(g[sel], f"nearest {k} in {lab}")
                      + f"  ratio-of-means={100*(e_ref[sel].mean()/e_new[sel].mean()-1):6.1f}%"
                      + f"  <err P+Pgm>={e_ref[sel].mean():.4g}  max d={dd[sel].max():.2f}")
        rho = [(spearmanr(theta[:, i], g).statistic, names[i]) for i in range(len(names))]
        rho.sort(key=lambda t: -abs(t[0]))
        print("Spearman(gain, param): " + ", ".join(f"{p} {r:+.2f}" for r, p in rho))
        rho_e = spearmanr(e_ref, g).statistic
        print(f"Spearman(gain, err P+Pgm) {rho_e:+.2f}")


if __name__ == "__main__":
    if "--from-npz" not in sys.argv:
        load()
    analyze()
