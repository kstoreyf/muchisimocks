"""build_paper_figures_cache.py

Build the paper_figures_cache pickles for notebooks/2026-11-22_paper_figures.ipynb on a compute node, so the notebook
(whose kernel runs on the login node, 2 GB per-user memory cap) only reads cached arrays and plots.

Each figure is run exactly as its notebook cell does (same ensemble scheme, k_members, arguments) with
eku.ALLOW_PARTIAL_ENSEMBLES = False (as in the notebook since 2026-12-07: caches are only written for complete
ensembles). --build overwrites existing caches (old ones may predate the current members / MEMBER_REPLACEMENTS).
--read then runs each figure again in a fresh process from the caches and prints its peak memory, i.e. what the
notebook cell will need. Figures are not saved here (the notebook saves them).

Figures without a cache (contours 3, 6, 7, B1, B2; FoB/FoM 8, 9) load only single-observation sample files and
are computed in the notebook; --read reports their peak memory too.

  sbatch --job-name=build_paper_figures_cache jobs/job_build_paper_figures_cache.s
  (= python build_paper_figures_cache.py --build --read, from code_auxiliary/, env_v2.sh sourced)
"""
import argparse
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

# (name, ensemble scheme, call) -- mirrors the notebook cells
FIGURES = [
    ("fig2", "top3_settings", "pf.plot_fig2_statistics_ranges()"),
    ("fig3", "top3_settings", "pf.plot_fig3_cosmic_variance_contours()"),
    ("fig4", "top3_settings", "pf.plot_fig4_coverage_binned_diff()"),
    ("fig5", "top3_settings", "pf.plot_fig5_coverage_pp_center()"),
    ("fig6", "top3_settings", "pf.plot_fig6_shame_contours()"),
    ("fig7", "top3_settings",
     "pf.plot_fig7_noise_impact_contours_nbars(param_names=list(pf.PARAM_NAMES_ZOOM) + ['b2', 'bs2'])"),
    ("fig8", "top3_fresh", "pf.plot_fig8_scale_dependence_fob3_nbars()"),
    ("fig9", "top3_fresh", "pf.plot_fig9_scale_dependence_overall_kmax_fom3_nbars()"),
    ("fig10", "top3_fresh", "pf.plot_fig10_convergence_pgg_b_pgm(k_members=1)"),
    ("fig11", "top3_fresh", "pf.plot_fig11_convergence_all_combos(k_members=1)"),
    ("figA", "top3_settings", "pf.plot_figA_mean_vs_indiv_means_contours()"),
    ("figB1", "top3_settings", "pf.plot_figB1_cosmic_variance_full_posteriors()"),
    ("figB2", "top3_settings", "pf.plot_figB2_shame_full_posteriors()"),
    ("figC_ranking", "top3_settings", "pf.plot_figC_sweep_ranking()"),
    ("figC_scatter", "top3_settings", "pf.plot_figC_seed_vs_hparam_scatter()"),
]


def setup():
    os.environ["MUCHISIMOCKS_DATA"] = "/scratch/kstoreyf/muchisimocks/data_v2"
    os.environ["MUCHISIMOCKS_RESULTS"] = "/scratch/kstoreyf/muchisimocks/results_v2"
    sys.path.insert(0, str(REPO_ROOT / "code"))
    os.chdir(REPO_ROOT / "notebooks")   # same cwd as the notebook
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import ensemble_kmax_utils as eku
    import plotter_figs as pf
    pf.configure_figures(save=False)
    eku.set_allow_partial_ensembles(False)
    return eku, pf, plt


def maxrss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def run_one(name, overwrite):
    eku, pf, plt = setup()
    pf.OVERWRITE_CACHE = overwrite
    rss0 = maxrss_gb()
    scheme, call = next((s, c) for n, s, c in FIGURES if n == name)
    eku.set_ensemble_scheme(scheme)
    t0 = time.time()
    eval(call)
    eku.report_partial_ensembles(name)
    plt.close("all")
    print(f"RESULT {name:13s} {'build' if overwrite else 'read '}  {time.time() - t0:7.1f} s  "
          f"peak RSS {maxrss_gb():5.2f} GB (after imports {rss0:4.2f} GB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="rebuild (overwrite) every cache")
    ap.add_argument("--read", action="store_true", help="rerun each figure from cache, one process each")
    ap.add_argument("--only", nargs="+", help="figure names (default: all)")
    ap.add_argument("--_one", help=argparse.SUPPRESS)
    ap.add_argument("--_overwrite", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a._one:
        run_one(a._one, a._overwrite)
        return
    names = a.only or [n for n, _, _ in FIGURES]
    for mode, flag in (("build", a.build), ("read", a.read)):
        if not flag:
            continue
        for n in names:   # fresh process per figure: peak RSS is per figure, as in a notebook cell
            cmd = [sys.executable, __file__, "--_one", n] + (["--_overwrite"] if mode == "build" else [])
            r = subprocess.run(cmd)
            if r.returncode:
                print(f"RESULT {n:13s} {mode}  FAILED (exit {r.returncode})", flush=True)


if __name__ == "__main__":
    main()
