"""make_seed_scatter_full_rand16.py

Seed scatter at fixed hyperparameters for the hyperparameter / ensembling appendix (user, 2026-12-09): the top
setting of P + P_gm + B at the fiducial cuts (kpgm0.37), seeds 0-7. Seed 0 is the fiducial member 0; seeds 1-2
exist; seeds 3-7 are new. Per seed: what Fig C (plot_figC_seed_vs_hparam_scatter) reads, as make_figc_seed2_rand16.py:
training (skipped where finished) + SHAMe (3 densities) + coverage inner500. The job skips finished trainings / tests.

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_seed_scatter_full_rand16.py
  sbatch --job-name=train_seed_scatter_full --array=0-6 jobs/job_train_v2.s jobs/lists/seed_scatter_full_rand16.txt
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import generate_config_inference as gci  # noqa: E402

SEEDS = range(1, 8)


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    assert gci.SWEEP_MASKS["pgm"] == "_kpgm0.37", "expects the kpgm0.37 fiducial"
    kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    masks = gci.tags_mask_for_sweep(mff.PPB)
    lines = []
    for seed in SEEDS:
        ln = mff.line(mff.PPB, masks, 0, seed, kw, matched=False, coverage=True, coverage_subset="inner500")
        assert f"_seed{seed}" in ln.split()[0], ln.split()[0]
        lines.append(ln)
    fn = mff.DIR_LISTS / "seed_scatter_full_rand16.txt"
    fn.write_text("\n".join(lines) + "\n")
    print(f"wrote {fn} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
