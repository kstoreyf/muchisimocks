"""make_conv_grid_combos_rand16.py

Training-set convergence grid for Fig 11 (all statistics combos) for P, P+B and P+P_gm (user, 2026-11-26); P+P_gm+B's
grid is make_conv_grid_rand16.py. Same grid (plotter_figs.n_cosmo_arr x bx_arr, 7 x 6, minus the fiducial (10000, 32)
point = the fiducial network itself), TOP model (setting 1, seed 0) at each combo's fiducial cut, as the k_members=1
first version of Fig 11.
Per grid network: training + coverage on inner500 (plotter_figs.CONV_COVERAGE_SUBSET, what Fig 11 reads). No SHAMe:
Fig 11 reads coverage only (P+P_gm+B's grid has SHAMe for Fig 10).

One list per combo, largest training sets first: jobs/lists/conv_grid_top_<stats>_rand16.txt.

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_conv_grid_combos_rand16.py
  sbatch --job-name=train_conv_grid_top_<stats> --array=0-40 jobs/job_train_v2.s jobs/lists/conv_grid_top_<stats>_rand16.txt
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import generate_config_inference as gci  # noqa: E402
import plotter_figs  # noqa: E402

STATS = {"pk": mff.P, "pk_bispec": mff.PB, "pk_pgm": ["pk", "pgm"]}


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    assert gci.SWEEP_MASKS["pgm"] == "_kpgm0.37", "expects the kpgm0.37 fiducial"
    assert plotter_figs.CONV_COVERAGE_SUBSET == "inner500"
    kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    fid = (gci.N_TRAIN_SWEEP, gci.BX_SWEEP)
    grid = sorted(((n, bx) for n in plotter_figs.n_cosmo_arr for bx in plotter_figs.bx_arr if (n, bx) != fid),
                  key=lambda t: -t[0] * t[1])
    for name, stats in STATS.items():
        masks = gci.tags_mask_for_sweep(stats)
        lines = [mff.line(stats, masks, 0, 0, kw, ood=False, matched=False, coverage=True,
                          coverage_subset=plotter_figs.CONV_COVERAGE_SUBSET, n_train=n, bx=bx) for n, bx in grid]
        fn = mff.DIR_LISTS / f"conv_grid_top_{name}_rand16.txt"
        fn.write_text("\n".join(lines) + "\n")
        print(f"{name} {''.join(masks)}: wrote {fn} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
