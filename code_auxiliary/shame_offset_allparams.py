#!/usr/bin/env python3
"""Unsigned |mean - truth|/std on SHAMe (lo/fid/hi n̄) for every param and stats combo, K=3 ensembles (2026-12-09).

Same definition as the paper's FoBSigma* (posterior std after unreparameterizing), for all combos; also the phase-matched mock and SHAMe minus matched.
sbatch --job-name=shame_offset_allparams jobs/job_shame_offset_allparams.s
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import compute_paper_quantities as cpq  # noqa: E402  (sets the v2 env vars)
import utils_inference  # noqa: E402

PARAMS = ["omega_cold", "sigma8_cold", "b1", "b2", "bs2", "bl"]
COMBOS = ("pk", "pk_b", "pk_pgm", "pk_pgm_b")
TAGS = ("_nbar0.00011", "_nbar0.00022", "_nbar0.00054")

def moments(combo, test_mode, tag):
    samples, names = cpq._load_ensemble_samples(combo, test_mode=test_mode, tag_mock=tag,
                                                n_total=cpq.N_ENSEMBLE_DRAWS)
    if samples.ndim == 3:
        samples = samples[:, 0, :]
    su, nu = utils_inference.unreparameterize_theta(samples, list(names))
    nu = [str(n) for n in nu]
    idx = [nu.index(p) for p in PARAMS]
    return su[:, idx].mean(axis=0), su[:, idx].std(axis=0, ddof=1)


def row(label, vals):
    print(f"{label:<34}" + "".join(f"{abs(v):>12.2f}" for v in vals), flush=True)


print("rows (unsigned): SHAMe |mean-truth|/std; matched |mean-truth|/std; SHAMe-minus-matched |mu_s-mu_m|/std_SHAMe")
print(f"{'combo n̄ quantity':<34}" + "".join(f"{p:>12}" for p in PARAMS))
for combo in COMBOS:
    for tag in TAGS:
        truth = np.array([cpq._true_values_shame(tag, PARAMS)[p] for p in PARAMS])
        mu_s, sd_s = moments(combo, "shame", tag)
        row(f"{combo} {tag} SHAMe", (mu_s - truth) / sd_s)
        try:
            mu_m, sd_m = moments(combo, "matchedmean", tag)
        except Exception as e:  # noqa: BLE001
            print(f"{combo} {tag} matched: not available ({type(e).__name__})", flush=True)
            continue
        row(f"{combo} {tag} matched", (mu_m - truth) / sd_m)
        row(f"{combo} {tag} SHAMe-matched", (mu_s - mu_m) / sd_s)
