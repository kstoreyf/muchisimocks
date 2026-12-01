"""make_ppb_setting3_retrain_rand16.py

0.4-nat rule retrains for P+P_gm+B setting 3 (zr8o6ys9, _nbest2; make_ppb_setting3_ext_rand16.py): seed 1 where seed 0
is > 0.4 nats above the best member at that cut (check_ppb_setting3_transfer.py --all). The retrain replaces seed 0
there (add it to ensemble_kmax_utils.MEMBER_REPLACEMENTS once it passes). Same tests as the slice lines.
2026-11-28 (user OK): kb0.37 (seed 0 +0.71, converged at epoch 166). kb0.31 (+0.51) was still training: add it here
if it ends failing.

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_ppb_setting3_retrain_rand16.py
  sbatch --job-name=train_ppb_setting3_retrain_rand16 --array=0-<n-1> jobs/job_train_v2.s \
      jobs/lists/ppb_setting3_retrain_rand16.txt
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import generate_config_inference as gci  # noqa: E402
from make_ppb_nbest2_rand16 import KPGM_SWEEP, masks  # noqa: E402

# (nth setting, kpgm, kb); keep line order fixed: running tasks re-read their line on requeue.
# 2026-11-28 (user OK): setting 1 (nth 0) at kb0.11 is +0.42 behind setting 3 there.
RETRAIN = [(2, KPGM_SWEEP, 0.37), (0, KPGM_SWEEP, 0.11)]


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    lines = [mff.line(mff.PPB, masks(kpgm, kb), nth, 1, kw) for nth, kpgm, kb in RETRAIN]
    fn = mff.DIR_LISTS / "ppb_setting3_retrain_rand16.txt"
    fn.write_text("\n".join(lines) + "\n")
    print(f"wrote {fn} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
