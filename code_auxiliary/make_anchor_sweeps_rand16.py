"""make_anchor_sweeps_rand16.py

Hyperparameter re-tuning at two convergence-grid anchor points (user, 2026-12-07): do the hyperparameters tuned at the
fiducial training set (10000 cosmologies x bx 32 = 320k) transfer to smaller training sets? Anchors (n_cosmo, bx):
(2000, 4) = 8k and (6000, 8) = 48k, ~evenly spaced in log N_train with the fiducial 320k. All 4 combos at the fiducial
cuts (P and P+P_gm+B first). Compared in notebooks/2026-11-24_v2_checks_calibration.ipynb §3.

1. Sweeps (submitted 2026-12-07 with the N_TRAIN / BX override of code/submit_scripts/submit_inf_train_sweep.sh):
     N_TRAIN=2000 BX=4 bash code/submit_scripts/submit_inf_train_sweep.sh pk [pgm] [bispec]
     N_TRAIN=6000 BX=8 bash code/submit_scripts/submit_inf_train_sweep.sh ...
   -> results_sbi/sbi<...>_rp_bx{bx}_ntrain{n}_sweep-rand16/
2. Scatter (this script, `python make_anchor_sweeps_rand16.py scatter`): seed-1 retrains of the existing grid networks
   at the anchors (fiducial-sweep hyperparameters, as the grid's seed-0 networks), + inner500 coverage. Seed 0 vs 1
   gives the single-network scatter that the tuned-vs-transferred difference is judged against.
     sbatch --job-name=train_anchor_scatter_seed1 --array=0-7 jobs/job_train_v2.s jobs/lists/anchor_scatter_seed1_rand16.txt
3. Tuned networks (`python make_anchor_sweeps_rand16.py tuned`, once a sweep is complete and choose_best_run.py has
   written its best_run.txt):
     python choose_best_run.py --tags_stat _pk --bx 4 --n-train 2000 --noise-modes noisy   (from code/)
   Retrains the top trial's hyperparameters with seed 1 (fresh seed: no winner's-curse selection on the training
   noise, as top3_fresh) into ..._bx{bx}_ntrain{n}_best-rand16anchor[..]_seed1, + inner500 coverage. The tag differs
   from the grid networks' _best-rand16 so nothing is overwritten; sweep_name points at the anchor sweep.
     sbatch --job-name=train_anchor_tuned --array=0-<n-1> jobs/job_train_v2.s jobs/lists/anchor_tuned_rand16.txt
4. Anchor-tuned convergence grid (`python make_anchor_sweeps_rand16.py grid`, user 2026-12-07): every grid point
   with N_train = n_cosmo * bx below the fiducial group is retrained with the hyperparameters of its nearest anchor
   in log N_train (fiducial 320k counts as the third anchor; grid points nearest it keep their existing networks).
   Boundaries: sqrt(8k*48k) ~ 20k, sqrt(48k*320k) ~ 124k. K=1; seed = n_cosmo + bx (unique per grid point, so the
   grid scatter is not shared across points as with the seed-0 grid). Names: _best-rand16anchor{8k,48k}[..]_seed{s}.
     sbatch --job-name=train_anchor_grid --array=0-<n-1>%40 jobs/job_train_v2.s jobs/lists/anchor_grid_rand16.txt

Run with env_v2.sh sourced (seconds; login node is fine).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import numpy as np  # noqa: E402
import yaml  # noqa: E402
import generate_config_inference as gci  # noqa: E402

ANCHORS = [(2000, 4), (6000, 8)]           # (n_cosmo, bx)
COMBOS = [mff.P, mff.PPB, ["pk", "pgm"], mff.PB]
TAG_TUNED = gci.TAG_SWEEP + "anchor"       # names the tuned networks; hyperparameters from the anchor sweep
SUBSET = "inner500"
N_TRAIN_FID = gci.N_TRAIN_SWEEP * gci.BX_SWEEP   # 320k
N_COSMO_GRID = [500, 1000, 2000, 4000, 6000, 8000, 10000]   # as plotter_figs.n_cosmo_arr / bx_arr
BX_GRID = [1, 2, 4, 8, 16, 32]


def nearest_anchor(n_train_total):
    """(n_cosmo, bx) of the anchor nearest in log N_train, or None if the fiducial 320k is nearest."""
    cands = [(abs(np.log(n_train_total / (n * bx))), (n, bx)) for n, bx in ANCHORS]
    cands.append((abs(np.log(n_train_total / N_TRAIN_FID)), None))
    return min(cands, key=lambda c: c[0])[1]


def anchor_label(n, bx):
    return f"{n * bx // 1000}k"


def coverage_test(stats, masks, tag_sweep, seed, n, bx):
    return gci.generate_test_config_from_preset(
        "coverage", tag_params="_p5_n10000", noise_mode="noisy", overwrite=True, idxs_obs_subset=SUBSET,
        statistics=stats, tags_mask=masks, tag_sweep=tag_sweep, nth_best_run=None, seed=seed, n_train=n, bx=bx)


def scatter(kw):
    return [mff.line(stats, gci.tags_mask_for_sweep(stats), 0, 1, kw, ood=False, matched=False, coverage=True,
                     coverage_subset=SUBSET, n_train=n, bx=bx)
            for stats in COMBOS for n, bx in ANCHORS]


def tuned(kw):
    lines = []
    for stats in COMBOS:
        masks = gci.tags_mask_for_sweep(stats)
        for n, bx in ANCHORS:
            sweep = gci.build_sweep_name("muchisimocks", stats, kw["tag_params"], kw["tag_biasparams"],
                                         kw["tag_noise"], True, gci.TAG_SWEEP, tags_mask=masks, bx=bx, n_train=n)
            sweep_dir = Path(os.environ["MUCHISIMOCKS_RESULTS"]) / "results_sbi" / f"sbi{sweep}"
            if not (sweep_dir / "best_run.txt").is_file():
                print(f"skip (no best_run.txt yet): {'_'.join(stats)} n{n} bx{bx}")
                continue
            fn = gci.generate_train_config(overwrite=True, statistics=stats, tags_mask=masks, run_mode="best",
                                           tag_sweep=TAG_TUNED, seed=1, n_train=n, bx=bx, **kw)
            cfg = yaml.safe_load(open(fn))
            cfg["sweep_name"] = sweep              # hyperparameters from the anchor sweep's top trial
            with open(fn, "w") as f:
                yaml.dump(cfg, f, default_flow_style=False)
            lines.append(" ".join(mff.rel(f) for f in (fn, coverage_test(stats, masks, TAG_TUNED, 1, n, bx))))
            print(f"{'_'.join(stats):15s} n{n} bx{bx} -> {cfg['tag_inf']}")
    return lines


def grid(kw):
    lines = []
    for stats in COMBOS:
        masks = gci.tags_mask_for_sweep(stats)
        for bx in BX_GRID:
            for n in N_COSMO_GRID:
                a = nearest_anchor(n * bx)
                if a is None:
                    continue                       # nearest the fiducial: existing grid network stands
                na, bxa = a
                sweep = gci.build_sweep_name("muchisimocks", stats, kw["tag_params"], kw["tag_biasparams"],
                                             kw["tag_noise"], True, gci.TAG_SWEEP, tags_mask=masks, bx=bxa, n_train=na)
                sweep_dir = Path(os.environ["MUCHISIMOCKS_RESULTS"]) / "results_sbi" / f"sbi{sweep}"
                assert (sweep_dir / "best_run.txt").is_file(), f"no best_run.txt: {sweep_dir}"
                tag_sweep = TAG_TUNED + anchor_label(na, bxa)
                seed = n + bx
                fn = gci.generate_train_config(overwrite=True, statistics=stats, tags_mask=masks, run_mode="best",
                                               tag_sweep=tag_sweep, seed=seed, n_train=n, bx=bx, **kw)
                cfg = yaml.safe_load(open(fn))
                cfg["sweep_name"] = sweep          # hyperparameters from the nearest anchor sweep's top trial
                with open(fn, "w") as f:
                    yaml.dump(cfg, f, default_flow_style=False)
                lines.append(" ".join(mff.rel(f) for f in (fn, coverage_test(stats, masks, tag_sweep, seed, n, bx))))
    return lines


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    assert sys.argv[1:] in (["scatter"], ["tuned"], ["grid"]), "usage: python make_anchor_sweeps_rand16.py scatter|tuned|grid"
    kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    stage = sys.argv[1]
    lines = {"scatter": scatter, "tuned": tuned, "grid": grid}[stage](kw)
    fn = mff.DIR_LISTS / {"scatter": "anchor_scatter_seed1_rand16.txt", "tuned": "anchor_tuned_rand16.txt",
                          "grid": "anchor_grid_rand16.txt"}[stage]
    fn.write_text("\n".join(lines) + "\n")
    print(f"wrote {fn} ({len(lines)} lines)")
    for ln in lines:
        print("  ", Path(ln.split()[0]).name)


if __name__ == "__main__":
    main()
