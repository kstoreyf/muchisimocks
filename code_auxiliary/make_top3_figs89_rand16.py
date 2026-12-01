"""make_top3_figs89_rand16.py

K=3 networks for paper Figs 8-9 (user, 2026-11-28: "do the k=3 ensemble for all"; K=1 vs K=3 comparison in
compare_fig8_k1_k3.py showed K=1 points scattering by up to ~30%).

  Fig 9 (overall k_max): every non-fiducial point of make_overall_kmax_rand16.points() for all 4 combos,
      top-3 settings (nth 0/1/2), seed 0. These are not the sweep cut, so top3_fresh uses seed 0 there.
  Fig 8 (k_max^{P_gm} slice of P+P_gm, kp0.37): kpgm over data_loader.K_CUTS except the sweep cut 0.37
      (whose seed-1 retrains already exist), nth 0/1/2, seed 0. Mirrors make_kpgmslice_top3_rand16.py (P+P_gm+B).

Tests per model: SHAMe at the 3 densities, phase-matched mocks at the 3 densities (individual + mean), as in
make_overall_kmax_rand16.py. A line is written only where the model or its fiducial-density SHAMe test is missing
(finished trainings / tests are skipped on rerun anyway). Order: Fig 9 lines, then the Fig 8 lines.

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_top3_figs89_rand16.py
  sbatch --job-name=train_top3_figs89_rand16 --array=0-<n-1> jobs/job_train_v2.s jobs/lists/top3_figs89_rand16.txt
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import data_loader  # noqa: E402
import ensemble_kmax_utils as eku  # noqa: E402
import generate_config_inference as gci  # noqa: E402
from make_overall_kmax_rand16 import points  # noqa: E402

KP, KPGM_SWEEP = 0.37, 0.37


def done(stats, tags_mask, nth):
    """Model trained and its fiducial-density SHAMe test written (top3_settings name = seed 0)."""
    mask = "".join(tags_mask)
    d = eku.model_dir(stats, mask, nth)
    return (d / "posterior.p").is_file() and eku.member_samples_path(stats, mask, nth, test_mode="shame").is_file()


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    assert gci.SWEEP_MASKS["pgm"] == data_loader.kcut_tag("pgm", KPGM_SWEEP), "expects the kpgm0.37 fiducial"
    eku.set_ensemble_scheme("top3_settings")
    kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    todo = [("fig9", s, m) for s, m in points(["_".join(r) for r in eku.STAT_ROWS])]
    todo += [("fig8", ["pk", "pgm"], [data_loader.kcut_tag("pk", KP), data_loader.kcut_tag("pgm", k)])
             for k in data_loader.K_CUTS if k != KPGM_SWEEP]
    lines, n_skip = [], 0
    for fig, stats, tags_mask in todo:
        for nth in (0, 1, 2):
            if done(stats, tags_mask, nth):
                n_skip += 1
                continue
            lines.append(mff.line(stats, tags_mask, nth, 0, kw))
            print(f"{fig} {'_'.join(stats):15s} {''.join(tags_mask):28s} nth{nth}")
    fn = mff.DIR_LISTS / "top3_figs89_rand16.txt"
    fn.write_text("\n".join(lines) + "\n")
    print(f"wrote {fn} ({len(lines)} lines; {n_skip} already done)")


if __name__ == "__main__":
    main()
