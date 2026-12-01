"""make_ppb_setting3_ext_rand16.py

New P+P_gm+B setting 3 (2026-11-24, user decision): the ext3 grid trial zr8o6ys9 (512 / 1e-4 / 8 transforms /
batch 256, val -2.658) replaces bydsd9rq (-2.425; 0.43-0.89 nats behind at every kb). It is the 2nd-best trial of the
targeted grid, not its best (xi4em9br -2.680, 0.02 apart, within seed scatter), to avoid taking the top of that search. Settings 1-2 stay the original
rand16 top 2 (31l8dqjp, b1q72uvf) for minimal change; best_runs.txt was set by hand to these three (SWEEP_SIZE_NOTE.md
in the sweep dir; do not rerun choose_best --overwrite). The old nbest2 dirs are in
results_sbi/superseded_settings23_20261124/ (finished trainings are skipped on rerun, so they had to be moved out).

List (one line per model; same layout as make_ppb_nbest2_rand16.py, reordered so the transfer check starts first):
  - setting 3 (nbest2): kb0.27, kb0.37 (where the old setting 3 failed the 0.4-nat rule); the fiducial members (seed 1
    and the seed-0 copy of the sweep trial at kb0.24, + CV-set mean); the rest of the kb slice; the kpgm slice (seed 0)
  - setting 2 (nbest1): seed-1 retrain at kpgm0.27 (seed 0 fails the 0.4-nat rule there, +0.43; the retrain replaces it)
  - setting 2 (nbest1): CV-set mean for its two fiducial members (test only)
Tests: SHAMe at 3 densities, phase-matched (individual + mean). No coverage yet (user: check SHAMe / matched / CV mean
first; coverage inner500 + outer500 is a later test-only list).

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_ppb_setting3_ext_rand16.py
  sbatch --job-name=train_ppb_setting3_ext_rand16 --array=0-20 jobs/job_train_v2.s jobs/lists/ppb_setting3_ext_rand16.txt
Transfer check: python check_ppb_setting3_transfer.py [--all]
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import data_loader  # noqa: E402
import generate_config_inference as gci  # noqa: E402
from make_ppb_nbest2_rand16 import KPGM_SWEEP, KB_SWEEP, masks  # noqa: E402

KB_TRANSFER = (0.27, 0.37)
KPGM_RETRAIN_S2 = 0.27


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    assert gci.SWEEP_MASKS["pgm"] == data_loader.kcut_tag("pgm", KPGM_SWEEP), "expects the kpgm0.37 fiducial"
    kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    kb_rest = [kb for kb in data_loader.K_CUTS if kb not in KB_TRANSFER and kb != KB_SWEEP]
    s3 = ([(KPGM_SWEEP, kb, 0, False) for kb in KB_TRANSFER]                            # transfer check
          + [(KPGM_SWEEP, KB_SWEEP, 1, True), (KPGM_SWEEP, KB_SWEEP, 0, True)]          # fiducial (+CV mean)
          + [(KPGM_SWEEP, kb, 0, False) for kb in kb_rest]                              # rest of the kb slice
          + [(k, KB_SWEEP, 0, False) for k in data_loader.K_CUTS if k != KPGM_SWEEP])   # kpgm slice
    lines = [mff.line(mff.PPB, masks(kpgm, kb), 2, seed, kw, cvmean=fid) for (kpgm, kb, seed, fid) in s3]
    lines.append(mff.line(mff.PPB, masks(KPGM_RETRAIN_S2, KB_SWEEP), 1, 1, kw))
    lines += [mff.line(mff.PPB, masks(KPGM_SWEEP, KB_SWEEP), 1, seed, kw, train=False, ood=False, matched=False,
                       cvmean=True) for seed in (1, 0)]
    assert len(lines) == 21, len(lines)
    fn = mff.DIR_LISTS / "ppb_setting3_ext_rand16.txt"
    fn.write_text("\n".join(lines) + "\n")
    print(f"wrote {fn} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
