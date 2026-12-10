#!/usr/bin/env python3
"""Per-member b1 / s8*b1 offsets (mean-truth)/std for the fiducial full combo (kp0.37/kpgm0.37/kb0.24), 2026-12-08.

For each top3_settings member and the pooled K=3 ensemble, at each n-bar: SHAMe (single obs), phase-matched
mean data vector (_mean_pred), CV mean data vector, and CV-indiv shift <(mean_i - truth)/std_i> (fid n-bar only).
  sbatch --job-name=shame_offset_per_member jobs/job_shame_offset_per_member.s
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import compute_paper_quantities as cpq  # noqa: E402
import data_loader  # noqa: E402
import utils_inference  # noqa: E402
import utils_model  # noqa: E402

D = Path(cpq.os.environ["MUCHISIMOCKS_RESULTS"]) / "results_sbi"
BASE = "sbi_muchisimocks_pk_pgm_bispec_kp0.37_kpgm0.37_kb0.24_p5_n10000_biasnoisenestv2_p9_n320000_noisefly_rp_bx32_ntrain10000_best-rand16-topkpgm0.37"
MEMBERS = {"m0": BASE, "m1": BASE + "_nbest1", "m2": BASE + "_nbest2"}
ST = "pk_pgm_bispec_kp0.37_kpgm0.37_kb0.24"
NBARS = ("0.00011", "0.00022", "0.00054")
PARS = ("b1", "sigma8_cold_x_b1", "sigma8_cold")


def files(nb):
    return {"SHAMe": f"samples_test_shame_{ST}_nbar{nb}_pred.npy",
            "matched mean": f"samples_test_muchisimocks_{ST}_shamematched{nb}_p0_n10_biasshame{nb}_noisebest_p0_n1_noisematched_mean_pred.npy",
            **({"CV mean": f"samples_test_muchisimocks_{ST}_cvshamev2_p0_n1000_biasshame0.00022_noisebest_p0_n1_noisefly_mean_pred.npy",
                "CV-indiv shift": f"samples_test_muchisimocks_{ST}_cvshamev2_p0_n1000_biasshame0.00022_noisebest_p0_n1_noisefly_pred.npy"}
               if nb == "0.00022" else {})}


def load(d, fn):
    s = np.load(D / d / fn, mmap_mode="r")
    if s.ndim == 2:
        s = s[:, None, :]
    s = np.asarray(s[np.sort(np.random.default_rng(0).choice(s.shape[0], min(5000, s.shape[0]), replace=False))])
    names = [str(n) for n in np.loadtxt(D / d / "param_names.txt", dtype=str)]
    su, nu = utils_inference.unreparameterize_theta(s, names)
    nu = [str(n) for n in nu]
    return {pn: (s[:, :, names.index(pn)] if pn in names else su[:, :, nu.index(pn)]) for pn in PARS}


for nb in NBARS:
    t = dict(utils_model.cosmo_dict_shame)
    t.update(utils_model.bias_dict_shame[data_loader._tag_mock_shame_for_bias(f"_nbar{nb}")])
    t["sigma8_cold_x_b1"] = t["sigma8_cold"] * t["b1"]
    print(f"\n=== nbar {nb}  truth b1={t['b1']:.4f}  s8*b1={t['sigma8_cold_x_b1']:.4f} ===")
    print(f"{'test':16s} {'net':5s} | " + " | ".join(f"{p}: mean std z" for p in PARS))
    for test, fn in files(nb).items():
        draws = {}
        for lab, d in MEMBERS.items():
            draws[lab] = load(d, fn)
        draws["K=3"] = {pn: np.concatenate([draws[m][pn] for m in MEMBERS], axis=0) for pn in PARS}
        for lab, x in draws.items():
            cols = []
            for pn in PARS:
                mu, sd = x[pn].mean(0), x[pn].std(0, ddof=1)
                z = ((mu - t[pn]) / sd).mean()
                cols.append(f"{mu.mean():.4f} {sd.mean():.4f} {z:+.2f}")
            print(f"{test:16s} {lab:5s} | " + " | ".join(cols))
