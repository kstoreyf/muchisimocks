"""make_fiducial_members_coverage_rand16.py

Coverage (test only) for ensemble members 2-3 (settings 2-3, _nbest1 / _nbest2, seed 0 = top3_settings) at the
fiducial cut of each statistics combination, for Figs 4-5 of the 11-22 paper notebook (user, 2026-11-25; those
figures used K=1/3). One coverage subset per line (inner500 / outer500), so each task fits in 24 h; the full
1000-row files are then written by merge_coverage_subsets.py. A line is written only where that subset's
_pred.npy (and the full-set file) is missing.

Not included: P+P_gm+B setting 3 (_nbest2, zr8o6ys9): its coverage waits until SHAMe / matched / CV mean look fine
(user, 2026-11-24; make_ppb_setting3_ext_rand16.py).
P+P_gm _nbest2 is not trained yet (pkpgm_fiducial_nbest12_rand16.txt task 1): its lines go last, in a second list,
to submit with --dependency=afterok:<that task>.

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_fiducial_members_coverage_rand16.py
  sbatch --job-name=test_fiducial_members_coverage --array=0-<n-1> jobs/job_train_v2.s \
      jobs/lists/fiducial_members_coverage_rand16.txt
  sbatch --job-name=test_fiducial_members_coverage_pkpgm_nbest2 --array=0-1 --dependency=afterok:8189963_1 \
      jobs/job_train_v2.s jobs/lists/fiducial_members_coverage_pkpgm_nbest2_rand16.txt
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import generate_config_inference as gci  # noqa: E402
import paths  # noqa: E402

TAG_TEST_COV = "_coveragev2_p5_n1000_biasnoisecoveragev2_p9_n1000_noisefly"
TAIL = "_p5_n10000_biasnoisenestv2_p9_n320000_noisefly_rp_bx32_ntrain10000"
SUBSETS = ("inner500", "outer500")
# (stats, members nth); P+P_gm+B only setting 2 (setting 3 deferred, see docstring)
TODO = [(mff.P, (1, 2)), (mff.PB, (1, 2)), (["pk", "pgm"], (1, 2)), (mff.PPB, (1,))]
PKPGM_UNTRAINED = (("pk", "pgm"), 2)


def needed(stats, masks, nth, sub):
    d = (Path(paths.DIR_RESULTS) / "results_sbi" / f"sbi_muchisimocks_{'_'.join(stats)}{''.join(masks)}{TAIL}"
         f"{gci.best_tag(gci.TAG_SWEEP, None, stats)}_nbest{nth}")
    f = d / f"samples_test_muchisimocks_{'_'.join(stats)}{''.join(masks)}{TAG_TEST_COV}"
    return not Path(f"{f}_pred.npy").is_file() and not Path(f"{f}_{sub}_pred.npy").is_file()


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    now, later = [], []
    for stats, nths in TODO:
        masks = gci.tags_mask_for_sweep(stats)
        for nth in nths:
            for sub in SUBSETS:
                if not needed(stats, masks, nth, sub):
                    continue
                ln = mff.line(stats, masks, nth, 0, kw, train=False, ood=False, matched=False, coverage=True,
                              coverage_subset=sub)
                (later if (tuple(stats), nth) == PKPGM_UNTRAINED else now).append(ln)
                print(f"{'_'.join(stats):15s} nbest{nth} {sub}" + ("  (after training)" if later and later[-1] is ln else ""))
    for name, lines in (("fiducial_members_coverage_rand16", now),
                        ("fiducial_members_coverage_pkpgm_nbest2_rand16", later)):
        fn = mff.DIR_LISTS / f"{name}.txt"
        fn.write_text("\n".join(lines) + "\n")
        print(f"wrote {fn} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
