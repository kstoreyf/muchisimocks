"""contour_kde_factor_test.py

Render the paper contour figures (3, 6, 7, A, B) at trial KDE settings into figures/2026-12-09_contour_kde_test/,
without touching paper_figures_latest. ChainConsumer's KDE bandwidth is 2*kde*n^(-1/(4+d)) data sigmas, so the
current kde 2 / 10k draws draws contours x1.18 (1D) / x1.32 (2D) wider than the samples; kde 1 / 30k draws (all
three members' draws) gives x1.03 / x1.07.

Configs (suffix on each file name):
  _kde2_n10k : current settings, Fig A only (with the equal-n subsampling fix)
  _kde1_n30k : Figs 3, 6, 7, A, B

  sbatch --job-name=contour_kde_factor_test jobs/job_contour_kde_factor_test.s
"""
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ["MUCHISIMOCKS_DATA"] = "/scratch/kstoreyf/muchisimocks/data_v2"
os.environ["MUCHISIMOCKS_RESULTS"] = "/scratch/kstoreyf/muchisimocks/results_v2"
sys.path.insert(0, str(REPO_ROOT / "code"))
os.chdir(REPO_ROOT / "notebooks")   # same cwd as the notebook

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["savefig.dpi"] = 150
import ensemble_kmax_utils as eku
import plotter_figs as pf

OUT = REPO_ROOT / "figures" / "2026-12-09_contour_kde_test"
pf.configure_figures(save=True, fig_dir=OUT, fig_dir_latest=OUT, overwrite=True, ext="png")
eku.set_allow_partial_ensembles(False)
eku.set_ensemble_scheme("top3_settings")

FIGS = {
    "fig3": lambda s: pf.plot_fig3_cosmic_variance_contours(save_name="fig3_cosmic_variance_contours" + s),
    "fig6": lambda s: pf.plot_fig6_shame_contours(save_name="fig6_shame_contours" + s),
    "fig7": lambda s: pf.plot_fig7_noise_impact_contours_nbars(
        save_name="fig7_noise_impact_contours_nbars" + s, param_names=list(pf.PARAM_NAMES_ZOOM)),
    "figA": lambda s: pf.plot_figA_mean_vs_indiv_means_contours(save_name="figA_mean_vs_indiv_means_contours" + s),
    "figB": lambda s: pf.plot_figB_shame_full_posteriors(save_name="figB_shame_full_posteriors" + s),
}
CONFIGS = [   # (kde factor, draws, figures)
    (2.0, 10000, ["figA"]),
    (1.0, 30000, ["fig3", "fig6", "fig7", "figA", "figB"]),
]

for kde, n_draws, figs in CONFIGS:
    pf.CONTOUR_KDE, pf.CONTOUR_N_DRAWS = kde, n_draws
    suffix = f"_kde{kde:g}_n{n_draws // 1000}k"
    for name in figs:
        t0 = time.time()
        FIGS[name](suffix)
        plt.close("all")
        print(f"RESULT {name}{suffix}: {time.time() - t0:.0f} s", flush=True)
