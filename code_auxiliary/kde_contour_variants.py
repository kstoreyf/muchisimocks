"""kde_contour_variants.py

Render the paper contour figures (3, 6, 7, A, B) with alternative KDE settings, into
figures/2026-12-09_kde_contour_variants/<variant>/ (PNG), without touching paper_figures_latest.

ChainConsumer's KDE bandwidth is 2*kde*n^(-1/(4+d)) data sigmas, so contours are inflated by sqrt(1 + bw^2):
kde 2 / 10k draws (current) -> x1.18 1D, x1.32 2D; kde 1 / 30k draws -> x1.03 1D, x1.07 2D.

Variance-preserving shrink variants (ShrinkMegKDE): contours keep the sample covariance at any bandwidth.

  sbatch --job-name=kde_contour_variants jobs/job_kde_contour_variants.s
"""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
OUT_ROOT = REPO_ROOT / "figures" / "2026-12-09_kde_contour_variants"

# variant: (kde factor, contour draws, figures, variance-preserving shrink)
ALL = ["fig3", "fig6", "fig7", "figA", "figB"]
VARIANTS = {
    # "kde2_n10k": (2.0, 10000, ["figA"], False),   # current settings, Fig A with matched n (run 12-09, job 8601225)
    # "kde1_n30k": (1.0, 30000, ALL, False),        # all K=3 x 10k member draws (run 12-09, job 8601225)
    "shrink_kde1.5_n30k": (1.5, 30000, ALL, True),
    "shrink_kde2_n30k": (2.0, 30000, ALL, True),
}
CALLS = {   # as the notebook cells
    "fig3": "pf.plot_fig3_cosmic_variance_contours()",
    "fig6": "pf.plot_fig6_shame_contours()",
    "fig7": "pf.plot_fig7_noise_impact_contours_nbars(param_names=list(pf.PARAM_NAMES_ZOOM))",
    "figA": "pf.plot_figA_mean_vs_indiv_means_contours()",
    "figB": "pf.plot_figB_shame_full_posteriors()",
}

os.environ["MUCHISIMOCKS_DATA"] = "/scratch/kstoreyf/muchisimocks/data_v2"
os.environ["MUCHISIMOCKS_RESULTS"] = "/scratch/kstoreyf/muchisimocks/results_v2"
sys.path.insert(0, str(REPO_ROOT / "code"))
os.chdir(REPO_ROOT / "notebooks")   # same cwd as the notebook
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ensemble_kmax_utils as eku
import plotter_figs as pf
import numpy as np
from scipy import spatial
import chainconsumer.analysis
import chainconsumer.helpers
from chainconsumer.kde import MegKDE


class ShrinkMegKDE(MegKDE):
    """Variance-preserving KDE (Liu & West kernel shrinkage): the whitened samples are pulled toward their mean by
    sqrt(1 - bw^2) before the Gaussian kernel (bw in whitened units) is added, so the density keeps the samples'
    covariance whatever the bandwidth. Needs bw < 1; large bw Gaussianizes the shape."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.d = self.d * np.sqrt(max(1.0 - self.sigma ** 2, 0.0))
        self.tree = spatial.cKDTree(self.d)


def set_shrink(on):
    cls = ShrinkMegKDE if on else MegKDE
    chainconsumer.analysis.MegKDE = cls
    chainconsumer.helpers.MegKDE = cls

eku.set_allow_partial_ensembles(False)
eku.set_ensemble_scheme("top3_settings")
for variant, (kde, n_draws, figs, shrink) in VARIANTS.items():
    set_shrink(shrink)
    out = OUT_ROOT / variant
    pf.configure_figures(save=True, fig_dir=out, fig_dir_latest=out, overwrite=True, ext="png")
    pf.CONTOUR_KDE, pf.CONTOUR_N_DRAWS = kde, n_draws
    for name in figs:
        t0 = time.time()
        eval(CALLS[name])
        eku.report_partial_ensembles(name)
        plt.close("all")
        print(f"RESULT {variant} {name}: {time.time() - t0:.0f} s", flush=True)
