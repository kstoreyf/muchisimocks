"""make_figc_seed2_rand16.py

Seed-2 retrain of the top setting at the kpgm0.37 fiducial for P+P_gm and P+P_gm+B (user, 2026-11-26), so Fig C
(plot_figC_seed_vs_hparam_scatter) can drop old_pgm_fiducial=True: its "seeds" group is the top setting, seeds 0-2.
P and P+B already have _seed2. Per network: training + SHAMe (3 densities) + coverage inner500 (what Fig C reads).

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_figc_seed2_rand16.py
  sbatch --job-name=train_figc_seed2_rand16 --array=0-1 jobs/job_train_v2.s jobs/lists/figc_seed2_rand16.txt
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import generate_config_inference as gci  # noqa: E402


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    assert gci.SWEEP_MASKS["pgm"] == "_kpgm0.37", "expects the kpgm0.37 fiducial"
    kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    lines = [mff.line(stats, gci.tags_mask_for_sweep(stats), 0, 2, kw, matched=False, coverage=True,
                      coverage_subset="inner500") for stats in (mff.PPB, ["pk", "pgm"])]
    fn = mff.DIR_LISTS / "figc_seed2_rand16.txt"
    fn.write_text("\n".join(lines) + "\n")
    print(f"wrote {fn} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
