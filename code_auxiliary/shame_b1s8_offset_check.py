#!/usr/bin/env python3
"""Offset of the sampled combination sigma8*b1 (network parameter sigma8_cold_x_b1) on SHAMe / phase-matched, and
the pipeline shift at the SHAMe point from the 1000 CV-indiv mocks; b1 alongside for comparison. (2026-12-08)
z_mean = (mean-truth)/std; z_med = (median-truth)/half-w68; z_tail = equivalent 1D sigma of the posterior mass beyond truth.
  sbatch --job-name=shame_b1s8_offset jobs/job_shame_b1s8_offset_check.s
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import compute_paper_quantities as cpq  # noqa: E402
import data_loader  # noqa: E402
import utils_model  # noqa: E402
import utils_inference  # noqa: E402


def truth_for(tag_mock):
    t = dict(utils_model.cosmo_dict_shame)
    t.update(utils_model.bias_dict_shame[data_loader._tag_mock_shame_for_bias(tag_mock)])
    t["sigma8_cold_x_b1"] = t["sigma8_cold"] * t["b1"]
    return t


def cols(s, names):
    """Raw sampled sigma8_cold_x_b1 plus physical b1."""
    names = [str(n) for n in names]
    su, nu = utils_inference.unreparameterize_theta(s, names)
    nu = [str(n) for n in nu]
    return {"s8*b1": s[..., names.index("sigma8_cold_x_b1")], "b1": su[..., nu.index("b1")]}


def stats1(x, t):
    p16, p50, p84 = np.percentile(x, [16, 50, 84])
    f = np.clip((x < t).mean(), 1e-4, 1 - 1e-4)
    return (f"mean {x.mean():.4g} ± {x.std(ddof=1):.3g} [p16 {p16:.4g} p84 {p84:.4g}] truth {t:.4g}  "
            f"z_mean {(x.mean()-t)/x.std(ddof=1):+.2f}  z_med {(p50-t)/(0.5*(p84-p16)):+.2f}  z_tail {-norm.ppf(f):+.2f}")


def main():
    for tag_mock in ("_nbar0.00011", "_nbar0.00022", "_nbar0.00054"):
        t = truth_for(tag_mock)
        for combo in cpq.COMBO_KEYS:
            for tm in ("shame", "matchedmean"):
                try:
                    s, names = cpq._load_ensemble_samples(combo, test_mode=tm, tag_mock=tag_mock)
                except Exception as e:  # noqa: BLE001
                    print(f"[{combo} {tm} {tag_mock}] not available: {e}")
                    continue
                s = s[:, 0, :] if s.ndim == 3 else s
                c = cols(s, names)
                for k, key in (("s8*b1", "sigma8_cold_x_b1"), ("b1", "b1")):
                    print(f"{tag_mock} {combo:8s} {tm:11s} {k:5s}: " + stats1(c[k], t[key]) + f"  frac_err {c[k].std(ddof=1)/t[key]:.3f}")
    print("\n=== pipeline shift at the SHAMe point: 1000 CV-indiv mocks (fid n̄ truth) ===")
    t = truth_for("_nbar0.00022")
    for combo in cpq.COMBO_KEYS:
        try:
            s3, names = cpq._load_ensemble_samples(combo, test_mode="cvindiv")
        except Exception as e:  # noqa: BLE001
            print(f"[{combo}] not available")
            continue
        c = cols(cpq._subsample_draws_3d(s3), names)
        for k, key in (("s8*b1", "sigma8_cold_x_b1"), ("b1", "b1")):
            x = c[k]; mu, sd = x.mean(0), x.std(0, ddof=1)
            lo, hi = np.percentile(x, 16, 0), np.percentile(x, 84, 0)
            med = np.median(x, 0)
            print(f"[{combo}] {k:5s}: <mean>-truth = {mu.mean()-t[key]:+.4g} = {(mu.mean()-t[key])/sd.mean():+.2f} <std>;"
                  f" <median>-truth = {(med.mean()-t[key])/(0.5*(hi-lo)).mean():+.2f} <half-w68>;"
                  f" scatter/<std> {mu.std(ddof=1)/sd.mean():.2f}; frac truth in 68% {np.mean((lo<=t[key])&(t[key]<=hi)):.3f}")


if __name__ == "__main__":
    main()
