"""make_cvindiv_top_rand16.py

Per-realization CV-set test (`_cvshamev2_p0_n1000`, all 1000 mocks at the SHAMe cosmology, no `_mean`) for the
3 top3_settings members of P + P_gm + B (settings 1-3 = nbest 0/1/2, seed 0) at the fiducial cuts (kpgm0.37).
Paper Fig A1 + the mean_of_cvs quantities use it. Models exist, so the train entry is "none". One line per member,
on CPU (2026-11-28: GPU queue waits > 10 h); sampling saves per batch, so a timed-out task resumes on resubmit.

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_cvindiv_top_rand16.py
  sbatch --job-name=test_cvindiv_ppb_members --array=0-2 jobs/job_train_v2.s jobs/lists/cvindiv_top_rand16.txt
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import generate_config_inference as gci  # noqa: E402

FN_LIST = mff.DIR_LISTS / "cvindiv_top_rand16.txt"


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    assert gci.SWEEP_MASKS["pgm"] == "_kpgm0.37", "expects the kpgm0.37 fiducial"
    masks = gci.tags_mask_for_sweep(mff.PPB)
    lines = []
    for nth in (0, 1, 2):
        common = dict(statistics=mff.PPB, tags_mask=masks, tag_sweep=mff.TAG_SWEEP,
                      nth_best_run=None if nth == 0 else nth, seed=0)
        fn = gci.generate_test_config_from_preset(
            "fixed_cosmo_shame_sample", tag_params="_p5_n10000", noise_mode="noisy", overwrite=True, **common)
        assert Path(fn).is_file(), fn
        lines.append(f"none {mff.rel(fn)}")
    FN_LIST.write_text("\n".join(lines) + "\n")
    print(f"wrote {FN_LIST} ({len(lines)} lines)")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
