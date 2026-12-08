"""make_figs89_retrain_rand16.py

0.4-nat rule retrains for the Fig 8/9 K=3 networks (make_top3_figs89_rand16.py): seed 1 of a member whose best val
NLL is > 0.4 nats above the best member at its cut (2026-12-01 check of the training logs). Once a retrain passes,
add it to ensemble_kmax_utils.MEMBER_REPLACEMENTS. Same tests as the original lines (SHAMe + phase-matched).
  P+B     kp0.21_kb0.21     setting 2 (nth 1)  +0.46
  P+P_gm  kp0.34_kpgm0.34   setting 3 (nth 2)  +0.61   (Fig 9)
  P+P_gm  kp0.37_kpgm0.31   setting 3 (nth 2)  +0.52   (Fig 8)

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_figs89_retrain_rand16.py
  sbatch --job-name=train_figs89_retrain_rand16 --array=0-<n-1> jobs/job_train_v2.s jobs/lists/figs89_retrain_rand16.txt
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import generate_config_inference as gci  # noqa: E402

# (stats, tags_mask, nth, seed); keep the order fixed: running tasks re-read their line on requeue
# 2026-12-03: seed 1 passed for both P+P_gm lines; P+B seed 1 still +0.42 (3.472 vs 3.050) -> seed 2 (line 3).
RETRAIN = [
    (mff.PB, ["_kp0.21", "_kb0.21"], 1, 1),
    (["pk", "pgm"], ["_kp0.34", "_kpgm0.34"], 2, 1),
    (["pk", "pgm"], ["_kp0.37", "_kpgm0.31"], 2, 1),
    (mff.PB, ["_kp0.21", "_kb0.21"], 1, 2),
]


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    lines = [mff.line(stats, masks, nth, seed, kw) for stats, masks, nth, seed in RETRAIN]
    fn = mff.DIR_LISTS / "figs89_retrain_rand16.txt"
    fn.write_text("\n".join(lines) + "\n")
    print(f"wrote {fn} ({len(lines)} lines)")
    for ln in lines:
        print("  ", Path(ln.split()[0]).name)


if __name__ == "__main__":
    main()
