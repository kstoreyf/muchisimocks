#!/usr/bin/env python3
"""Are the narrow posteriors at the SHAMe parameter point calibrated? (2026-12-08)

At the SHAMe point (CV-mean, SHAMe, phase-matched, 1000 individual CV mocks) the sigma8/b1 widths are 2-4x narrower
than coverage mocks at similar b1. If honest, the scatter of the 1000 CV-indiv posterior means about the (common)
truth should be ~ the mean posterior width, and z = (mean - truth)/std should have std ~1 and ~68% within 1.
Runs for every combo whose cvindiv outputs exist (pk_pgm_b now; others once test_cvindiv_othercombos finishes).
  sbatch --job-name=cvindiv_calib jobs/job_cvindiv_calibration_check.s
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import compute_paper_quantities as cpq  # noqa: E402
import utils_inference  # noqa: E402

PARAMS = ["omega_cold", "sigma8_cold", "b1", "b2", "bs2"]


def main():
    truth = cpq._true_values_cv_mean()
    truth.update(cpq._true_values_shame_bias("_nbar0.00022", ["b2", "bs2"]))
    for combo in cpq.COMBO_KEYS:
        try:
            s3, names = cpq._load_ensemble_samples(combo, test_mode="cvindiv")
        except Exception as e:  # noqa: BLE001
            print(f"[{combo}] not available: {str(e)[:150]}")
            continue
        s3 = cpq._subsample_draws_3d(s3)
        su, nu = utils_inference.unreparameterize_theta(s3, list(names))
        nu = [str(n) for n in nu]
        print(f"\n[{combo}] n_obs={su.shape[1]}")
        for pn in PARAMS:
            x = su[:, :, nu.index(pn)]
            mu, sd = x.mean(0), x.std(0, ddof=1)
            w68 = 0.5 * (np.percentile(x, 84, axis=0) - np.percentile(x, 16, axis=0))
            z = (mu - truth[pn]) / sd
            lo, hi = np.percentile(x, 16, axis=0), np.percentile(x, 84, axis=0)
            print(f"  {pn:12s} truth {truth[pn]:.4g}  <mean> {mu.mean():.4g} (bias {(mu.mean()-truth[pn])/sd.mean():+.2f} <std>)"
                  f"  scatter of means {mu.std(ddof=1):.4g}  <std> {sd.mean():.4g}  <w68> {w68.mean():.4g}"
                  f"  ratio scatter/<std> {mu.std(ddof=1)/sd.mean():.2f}  std(z) {z.std():.2f}"
                  f"  frac truth in 68% {np.mean((lo <= truth[pn]) & (truth[pn] <= hi)):.3f}")


if __name__ == "__main__":
    main()
