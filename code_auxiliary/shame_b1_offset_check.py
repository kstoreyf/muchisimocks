#!/usr/bin/env python3
"""How far is the SHAMe b1 truth from the posterior, and is it a projection effect? (2026-12-08)

paper_quantities FoBSigma*Bo = |mean - truth| / std of the K=3 ensemble posterior (full stats combo) ~1.2-1.3 at
lo/fid n̄, but in Fig. 7 the truth looks to sit on the 1σ contour edge. For SHAMe and the phase-matched mock
(same ICs + truth, our forward model) at each n̄, and for the top network alone, report several offset definitions:
  z_mean   = (mean - truth)/std                 (the paper macro, signed)
  z_median = (median - truth)/(0.5*(p84-p16))
  z_tail   = Phi^-1(P(theta < truth)), signed so that >0 means truth below the posterior; equivalent 1D sigma
Projection / prior-volume test: on the coverage set, the signed z_mean of the full-combo posteriors for the
mocks nearest the SHAMe point (all 14 params, and (Om_c, s8, b1)) — the pipeline's own bias there.

sbatch --job-name=shame_b1_offset jobs/job_shame_b1_offset_check.s
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import compute_paper_quantities as cpq  # noqa: E402  (sets the v2 env vars)
import data_loader  # noqa: E402
import ensemble_kmax_utils as eku  # noqa: E402
import utils_inference  # noqa: E402
import utils_model  # noqa: E402

PARAMS = ["omega_cold", "sigma8_cold", "b1", "b2", "bs2"]
COMBOS = ("pk_pgm_b", "pk_pgm")


def unrep(samples, names):
    s, n = utils_inference.unreparameterize_theta(samples, list(names))
    return s, [str(x) for x in n]


def offsets(s1d, truth):
    mu, sd = s1d.mean(), s1d.std(ddof=1)
    p16, p50, p84 = np.percentile(s1d, [16, 50, 84])
    frac_below = np.clip((s1d < truth).mean(), 1e-4, 1 - 1e-4)
    return dict(mean=mu, std=sd, p16=p16, p50=p50, p84=p84, z_mean=(mu - truth) / sd,
                z_median=(p50 - truth) / (0.5 * (p84 - p16)), z_tail=-norm.ppf(frac_below),
                in68=bool(p16 <= truth <= p84))


def fmt(o):
    return (f"mean {o['mean']:.4g} ± {o['std']:.3g}  [p16 {o['p16']:.4g}, p50 {o['p50']:.4g}, p84 {o['p84']:.4g}]"
            f"  z_mean {o['z_mean']:+.2f}  z_median {o['z_median']:+.2f}  z_tail {o['z_tail']:+.2f}"
            f"  truth in 68%: {o['in68']}")


def single_obs(combo, test_mode, tag_mock, truth):
    stats, mask = cpq.COMBO_CONFIG[combo]
    s, names = cpq._load_ensemble_samples(combo, test_mode=test_mode, tag_mock=tag_mock)
    s = s[:, 0, :] if s.ndim == 3 else s
    su, nu = unrep(s, names)
    print(f"  [{combo} {test_mode} {tag_mock}] ensemble K=3")
    for pn in PARAMS:
        print(f"    {pn:12s} truth {truth[pn]:.4g}  " + fmt(offsets(su[:, nu.index(pn)], truth[pn])))
    # Top network alone (K=1) vs the K=3 ensemble: is the offset network scatter?
    sm, missing = eku.load_ensemble_member_samples(stats, mask, test_mode=test_mode, tag_mock=tag_mock,
                                                   k_members=1, n_total=cpq.N_ENSEMBLE_DRAWS)
    if sm is not None:
        sm = np.asarray(sm)
        sm = sm[:, 0, :] if sm.ndim == 3 else sm
        smu, nmu = unrep(sm, names)
        print(f"    top network only (K=1) b1: " + fmt(offsets(smu[:, nmu.index('b1')], truth['b1'])))


def main():
    truths = {}
    for tag_mock in ("_nbar0.00011", "_nbar0.00022", "_nbar0.00054"):
        t = dict(utils_model.cosmo_dict_shame)
        t.update(utils_model.bias_dict_shame[data_loader._tag_mock_shame_for_bias(tag_mock)])
        truths[tag_mock] = t
        print(f"\n===== {tag_mock}: truth " + ", ".join(f"{pn}={t[pn]:.4g}" for pn in PARAMS))
        for combo in COMBOS:
            for test_mode in ("shame", "matchedmean"):
                try:
                    single_obs(combo, test_mode, tag_mock, t)
                except Exception as e:  # noqa: BLE001
                    print(f"  [{combo} {test_mode}] FAILED: {e}")

    print("\n===== projection test: coverage mocks nearest the SHAMe (fid n̄) point, full combo =====")
    cosmo_vary, bias_vary, param_vary = cpq._training_param_names()
    theta = np.asarray(data_loader.load_theta_test(
        cpq.TAG_PARAMS_TEST_COV, cpq.TAG_BIASPARAMS_TEST_COV,
        cosmo_param_names_vary=cosmo_vary, bias_param_names_vary=bias_vary), dtype=float)
    t_shame = np.array([truths["_nbar0.00022"].get(pn, np.nan) for pn in param_vary])  # no noise-param truth
    pv_truth = [pn for pn, v in zip(param_vary, t_shame) if np.isfinite(v)]
    s3, names = cpq._load_ensemble_samples("pk_pgm_b", test_mode="coverage")
    s3 = cpq._subsample_draws_3d(s3)
    su, nu = unrep(s3, names)  # (n_draw, n_obs, n_par)
    n_obs = su.shape[1]
    theta = theta[:n_obs]
    scale = theta.std(axis=0)
    for pn in PARAMS:
        i_s, i_t = nu.index(pn), param_vary.index(pn)
        z = (su[:, :, i_s].mean(0) - theta[:, i_t]) / su[:, :, i_s].std(0, ddof=1)
        frac = np.clip((su[:, :, i_s] < theta[:, i_t]).mean(0), 1e-4, 1 - 1e-4)
        zt = -norm.ppf(frac)
        line = f"  {pn:12s} all {n_obs}: <z_mean> {z.mean():+.2f} (std {z.std():.2f}), <z_tail> {zt.mean():+.2f}"
        for lab, pns in (("all params w/ truth", pv_truth), ("(Om_c,s8,b1)", ["omega_cold", "sigma8_cold", "b1"])):
            idx = [param_vary.index(p) for p in pns]
            d = np.sqrt((((theta[:, idx] - t_shame[idx]) / scale[idx]) ** 2).sum(1))
            for k in (50, 100):
                sel = np.argsort(d)[:k]
                line += (f" | near{k} {lab}: <z_mean> {z[sel].mean():+.2f}±{z[sel].std()/np.sqrt(k):.2f}"
                         f", <z_tail> {zt[sel].mean():+.2f}")
        print(line)
    # b1 offset vs b1 truth / other params (prior-edge pull)
    zb = (su[:, :, nu.index("b1")].mean(0) - theta[:, param_vary.index("b1")]) / su[:, :, nu.index("b1")].std(0, ddof=1)
    from scipy.stats import spearmanr
    rho = sorted(((spearmanr(theta[:, i], zb).statistic, pn) for i, pn in enumerate(param_vary)), key=lambda x: -abs(x[0]))
    print("  Spearman(z_mean b1, param): " + ", ".join(f"{p} {r:+.2f}" for r, p in rho))


if __name__ == "__main__":
    main()
