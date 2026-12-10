"""make_conv_v1hp_test_rand16.py

Hyperparameter-transfer test for the convergence grid (notebooks/2026-11-24_v2_checks_calibration.ipynb §1/§2, 2026-12-07).
v2's P-only grid networks are overconfident in sigma8 at N_train ~16k-64k (68% coverage 0.63 at 16k vs v1's 0.76),
which v1 was not. v2 hyperparameters (h512, lr 1e-4, bs 256) were tuned at N_train = 320k; v1's (h128, lr 3e-4,
bs 32) at the same size but are smaller. Question: do v1's hyperparameters fix the mid-N_train calibration?

P alone at kp0.37 (v2 fiducial cut, v2 training set), bx=8, n_cosmo 2000 and 8000 (N_train 16k, 64k: where v1 and
v2 differ most; the v2-hparam grid points at the same (bx, n) exist). Hyperparameters from the top trial of the v1 P
sweep (copied into results_v2/results_sbi/ by make_v1hp_configs.py), as in make_v1hp_configs.py. Model names end in
_best-rand30v1. Test: inner500 coverage only (what the convergence plots read).

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_conv_v1hp_test_rand16.py
  sbatch --job-name=train_conv_v1hp_test_bx8 --array=0-1 jobs/job_train_v2.s jobs/lists/conv_v1hp_test_rand16.txt
"""
import os
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import yaml  # noqa: E402
import generate_config_inference as gci  # noqa: E402
from make_v1hp_configs import TAG_SWEEP, v1_sweep_name  # noqa: E402

STATS = ["pk"]
BX = 8
N_COSMO = (2000, 8000)
SUBSET = "inner500"
FN_LIST = mff.DIR_LISTS / "conv_v1hp_test_rand16.txt"


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    masks = gci.tags_mask_for_sweep(STATS)
    assert masks == ["_kp0.37"], masks
    kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    sweep_v1 = v1_sweep_name(STATS)
    sweep_dir = Path(os.environ["MUCHISIMOCKS_RESULTS"]) / "results_sbi" / f"sbi{sweep_v1}"
    top = gci.nth_passing_run_id(sweep_dir, 0)
    hp = pickle.load(open(sweep_dir / top / "config.pkl", "rb"))
    print("v1 top trial", top, {k: hp[k] for k in sorted(hp)})
    lines = []
    for n in N_COSMO:
        common = dict(statistics=STATS, tags_mask=masks, tag_sweep=TAG_SWEEP, seed=0, n_train=n, bx=BX)
        fn_train = gci.generate_train_config(overwrite=True, run_mode="best", **common, **kw)
        cfg = yaml.safe_load(open(fn_train))
        cfg["sweep_name"] = sweep_v1   # hyperparameters from the v1 sweep's top trial
        with open(fn_train, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False)
        fn_test = gci.generate_test_config_from_preset(
            "coverage", tag_params="_p5_n10000", noise_mode="noisy", overwrite=True, idxs_obs_subset=SUBSET, **common)
        lines.append(" ".join(mff.rel(f) for f in (fn_train, fn_test)))
        print(Path(fn_train).name, "->", cfg.get("tag_inf", ""))
    FN_LIST.write_text("\n".join(lines) + "\n")
    print(f"wrote {FN_LIST} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
