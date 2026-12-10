"""make_conv_bx32_matched_cvmean_rand16.py

Phase-matched (3 densities, mean + per-realization) and CV-mean tests for the P + P_gm + B convergence-grid networks
(top setting, seed 0, transferred hyperparameters `_best-rand16-topkpgm0.37`, as paper Figs 10-11): bx=32 at
n_cosmo 500-8000, and bx=1 at n_cosmo 500 / 2000 / 10000 (the networks of the §1 coverage triangle plots; lines 6-8), for the CV-mean / phase-matched / SHAMe triangle plots at the end of §1 of the 11-24 calibration nb (user, 2026-12-09). SHAMe tests
exist already (the job skips finished tests). Test only.

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_conv_bx32_matched_cvmean_rand16.py
  sbatch --job-name=test_conv_bx32_matched_cvmean --time=4:00:00 --array=0-8 jobs/job_train_v2.s \
      jobs/lists/conv_bx32_matched_cvmean_rand16.txt
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import generate_config_inference as gci  # noqa: E402

NETS = [(32, n) for n in (500, 1000, 2000, 4000, 6000, 8000)] + [(1, n) for n in (500, 2000, 10000)]   # (bx, n_cosmo)


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    assert gci.SWEEP_MASKS["pgm"] == "_kpgm0.37", "expects the kpgm0.37 fiducial"
    kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    masks = gci.tags_mask_for_sweep(mff.PPB)
    lines = []
    for bx, n in NETS:
        ln = mff.line(mff.PPB, masks, 0, 0, kw, train=False, ood=True, matched=True, cvmean=True, n_train=n, bx=bx)
        model_name = f"muchisimocks_pk_pgm_bispec{''.join(masks)}"
        assert f"_bx{bx}_ntrain{n}_best-rand16-topkpgm0.37_TEST_" in ln and model_name in ln, ln.split()[1]
        lines.append(ln)
    fn = mff.DIR_LISTS / "conv_bx32_matched_cvmean_rand16.txt"
    fn.write_text("\n".join(lines) + "\n")
    print(f"wrote {fn} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
