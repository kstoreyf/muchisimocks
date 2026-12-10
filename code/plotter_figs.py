"""Paper figure plotting for mucha-sim-mocks.

Shared config at top — edit tags, masks, colors, paths here.
Notebook should: import plotter_figs as pf; pf.plot_figN_...()
"""

from __future__ import annotations

# =============================================================================
# Bootstrap (REPO_ROOT) + Imports
# =============================================================================
import contextlib
import os
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

try:
    REPO_ROOT = Path(__file__).resolve().parents[1]
except NameError:
    REPO_ROOT = Path.cwd()
    if REPO_ROOT.name == "notebooks":
        REPO_ROOT = REPO_ROOT.parent

_CODE_DIR = str(REPO_ROOT / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import chi2

import paths
import plotter
import data_loader
import generate_params as genp
import utils_plot
import utils_model  # noqa: F401  (kept for notebook parity / downstream use)
import utils_inference
import utils_inference as ui

import ensemble_kmax_utils as eku
from ensemble_kmax_utils import (
    FIDUCIAL_CONFIGS,
    KCUT_FID_PK,
    KCUT_FID_B,
    KCUT_FID_PGM,
    KCUT_FID_OVERALL_CAPS,
    TAGS_CUTS_KB,
    TAGS_CUTS_KPGM,
    fiducial_mask_for_statistics,
    overall_k_mask,
    N_ENSEMBLE_K,
    load_ensemble_member_samples,
    model_dir,
    member_samples_path,
    ensemble_coverage_members_exist,
    TAG_PARAMS_TRAIN,
    TAG_BIASPARAMS_TRAIN,
    TAG_NOISE_TRAIN,
    TAG_PARAMS_TEST_COV,
    TAG_BIASPARAMS_TEST_COV,
    TAG_NOISE_TEST_COV,
    TAG_PARAMS_TEST_FIXED,
    TAG_BIASPARAMS_TEST_FIXED,
    TAG_NOISE_TEST_FIXED,
    TAG_DATAGEN_TEST_MEAN,
)

# =============================================================================
# Shared configuration (edit these)
# =============================================================================
bx = 32
n_train = 10000
from generate_config_inference import FIDUCIAL_MASKS, TAG_SWEEP, best_tag  # noqa: E402
import generate_config_inference as gci  # noqa: E402

data_mode = "muchisimocks"
tag_reparam = "_rp"

STATISTICS_ARR_FID = [list(stats) for stats, _ in FIDUCIAL_CONFIGS]
TAGS_MASK_FID = [mask for _, mask in FIDUCIAL_CONFIGS]
# pk, pk+pgm, pk+bispec, pk+bispec+pgm at the fiducial cuts (generate_config_inference.FIDUCIAL_MASKS)
COLORS_FID = ["#79D0EC", "#6BB756", "#9D86E0", "#B32168"]
N_ENSEMBLE_DRAWS = 5000
# Contour figures (3, 6, 7, A, B): KDE contours (2x ChainConsumer's default bandwidth, 40-point grid) of a 30k-draw
# equal-weight ensemble mixture (all K=3 x 10k member draws). The plotter default (8-bin histograms, smooth 4) gave
# blocky, cut-off contours; smoothed fine histograms stayed noisy (user, 2026-12-08). The KDE is variance-preserving
# (plotter._use_variance_preserving_kde, 2026-12-09): ChainConsumer's own KDE drew contours x1.18 (1D) / x1.32 (2D)
# wider than the samples at kde 2, 10k draws, and kde 1 (x1.03 / x1.07 at 30k) was too bumpy. Overlaid chains still
# share n (Fig A). FoB / FoM numbers keep N_ENSEMBLE_DRAWS.
CONTOUR_N_DRAWS = 30000
CONTOUR_KDE = 2.0
CONTOUR_KDE_GRID = 40


def _contour_smoothing(n_chains, grid=CONTOUR_KDE_GRID):
    """plot_contours_inf kwargs for the KDE contours of the paper contour figures."""
    return dict(bins_list=[grid] * n_chains, smooths=[0] * n_chains, kdes=[CONTOUR_KDE] * n_chains)

STAT_LABELS_SHORT = {
    "pk": r"$P_\mathrm{gg}$",
    "bispec": r"$B_\mathrm{ggg}$",
    "pgm": r"$P_\mathrm{gm}$",
}

DATA_MODE_TEST_SHAME = "shame"
TAG_MOCK_SHAME = "_nbar0.00022"

param_names_key, param_names_key_rp = utils_plot.get_param_names_key()
PARAM_NAMES_ZOOM = list(param_names_key)
# fiducial contour figures (Figs 3, 6): the key parameters plus the quadratic biases (user, 2026-12-07;
# Fig A back to the key parameters only, 2026-12-08)
PARAM_NAMES_CONTOURS = PARAM_NAMES_ZOOM + ["b2", "bs2"]
# Figs 3 and 6 also show the Laplacian bias b_lap (user, 2026-12-08); Fig 6 has no b_lap truth (SHAMe fit only)
PARAM_NAMES_CONTOURS_BL = PARAM_NAMES_CONTOURS + ["bl"]
idx_obs = 0

extents = {**genp.get_bounds("cosmo"), **genp.get_bounds("bias")}
extents_mid = extents.copy()
extents_mid["b1"] = [-0.4, 1.4]
extents_narrow = extents.copy()
extents_narrow["b1"] = [0.2, 0.7]
extents_contours = extents.copy()
extents_contours["b1"] = [0.0, 1.0]

FIGSIZE_CORNER = (5, 5)


def _corner_figsize(param_names):
    """FIGSIZE_CORNER for the 3 key parameters; 1.5 in per parameter for more (as Fig 7 with b2, bs2)."""
    n = len(param_names)
    return FIGSIZE_CORNER if n <= len(PARAM_NAMES_ZOOM) else (1.5 * n, 1.5 * n)


def _contour_extents(param_names, base):
    """Axis ranges for the key parameters from base; other parameters use the samples' range."""
    return {pn: base[pn] for pn in param_names if pn in PARAM_NAMES_ZOOM and pn in base}
FIGSIZE_ALL_PARAMS = (9, 9)
FONTSIZE_LEGEND = 12
FONTSIZE_LEGEND_FID_CONTOURS = 16  # Figs 3 and 6 (user, 2026-12-09: legends too small at 12)
# Contour legend (passed through plot_fiducial_contours / plot_contours_inf):
#   legend_location=(row, col)  subplot that owns the legend; (0, 1) = empty cell
#                               right of the first 1D hist on a 3-param corner
#   legend_loc='upper left'     matplotlib loc in that axes
#   loc_legend=(x, y)           bbox_to_anchor in that axes (None = no offset)
LOC_LEGEND = (1.02, 0.98)
KMAX_PK = KCUT_FID_PK  # fiducial P_gg cut
ANOISE_OPTION = "Anmult"

dir_sbi = paths.DIR_RESULTS / "results_sbi"
n_cosmo_max_stats = 100  # subsample for statistics range plots

FIG_DIR = REPO_ROOT / "figures" / "2026-09-10_paper_figures"
FIG_DIR_LATEST = REPO_ROOT / "figures" / "paper_figures_latest"
SAVE_FIGURES = False  # default off; override from the notebook via configure_figures()
OVERWRITE_FIGURES = True
FIG_EXT = "pdf"  # vector; override from notebook via configure_figures(ext=...)


def configure_figures(
    *,
    save=None,
    fig_dir=None,
    fig_dir_latest=None,
    overwrite=None,
    ext=None,
):
    """Set figure output options from the notebook (module-level globals).

    Examples
    --------
    >>> import plotter_figs as pf
    >>> pf.configure_figures(save=True, fig_dir=REPO_ROOT / "figures" / "my_run", ext="pdf")
    """
    global SAVE_FIGURES, FIG_DIR, FIG_DIR_LATEST, OVERWRITE_FIGURES, FIG_EXT
    if save is not None:
        SAVE_FIGURES = bool(save)
    if fig_dir is not None:
        FIG_DIR = Path(fig_dir)
    if fig_dir_latest is not None:
        FIG_DIR_LATEST = Path(fig_dir_latest)
    if overwrite is not None:
        OVERWRITE_FIGURES = bool(overwrite)
    if ext is not None:
        FIG_EXT = str(ext).lstrip(".")
    print(f"SAVE_FIGURES: {SAVE_FIGURES}")
    print(f"FIG_DIR: {FIG_DIR}")
    print(f"FIG_DIR_LATEST: {FIG_DIR_LATEST}")
    print(f"OVERWRITE_FIGURES: {OVERWRITE_FIGURES}")
    print(f"FIG_EXT: {FIG_EXT}")
    return {
        "SAVE_FIGURES": SAVE_FIGURES,
        "FIG_DIR": FIG_DIR,
        "FIG_DIR_LATEST": FIG_DIR_LATEST,
        "OVERWRITE_FIGURES": OVERWRITE_FIGURES,
        "FIG_EXT": FIG_EXT,
    }

# Intermediate products for slow coverage / convergence loads (under figures/, gitignored).
# Keyed on the results tree so caches built from one tree (e.g. v1 results) are never reused
# for another (MUCHISIMOCKS_RESULTS / env_v2.sh).
CACHE_DIR = paths.DIR_RESULTS / "paper_figures_cache"
OVERWRITE_CACHE = False  # True → recompute and overwrite existing cache files

# --- Fig 2 statistics ranges ---
COLOR_STAT = {"pk": COLORS_FID[0], "pgm": COLORS_FID[1], "bispec": COLORS_FID[2]}
SHAME_LINESTYLE = "--"
SHAME_LINEWIDTH = 1.4
LABELSIZE = 15
LEGENDSIZE = 12
TICKSIZE = 12  # axis tick labels (fig 2)
# SHAMe OOD: higher n̄ darker grey → lower n̄ lighter grey
NBAR_TAGS_STATS = ["_nbar0.00054", "_nbar0.00022", "_nbar0.00011"]
NBAR_COLORS_STATS = {
    "_nbar0.00054": "0.25",   # higher n̄ → darker
    "_nbar0.00022": "0.42",   # fiducial → mid grey
    "_nbar0.00011": "0.60",   # lower n̄ → lighter
}
# Legend entries are n̄ only; title "SHAMe high-fidelity mock" is set on the legend itself.
NBAR_LABELS_STATS = {
    "_nbar0.00054": r"$\bar{n}=5.4\times10^{-4}$",
    "_nbar0.00022": r"$\bar{n}=2.2\times10^{-4}$",
    "_nbar0.00011": r"$\bar{n}=1.1\times10^{-4}$",
}

# --- Fig 4 / 5 coverage ---
n_bins_fig4 = 10
PP_GAUSSIAN_SIGMA_REFS = (0.5, 0.8, 0.9, 1.1, 1.25, 2.0)
n_center = 500  # fig5 center subset size

# --- Fig 7 / 8 nbar scale ---
NBAR_TAGS_SCALE = ["_nbar0.00011", "_nbar0.00022", "_nbar0.00054"]
NBAR_LABELS = {
    "_nbar0.00011": r"$\bar{n}=1.1\times10^{-4}$",
    "_nbar0.00022": r"$\bar{n}=2.2\times10^{-4}$",
    "_nbar0.00054": r"$\bar{n}=5.4\times10^{-4}$",
}
COLOR_NOISY = COLORS_FID[3]
COLOR_MATCHED = "#E8743B"   # orange: phase-matched mock (Fig 7, shaded by n̄ like COLOR_NOISY)
STATISTICS_FULL_ROW = ["pk", "pgm", "bispec"]
TAG_MASK_FULL = fiducial_mask_for_statistics(STATISTICS_FULL_ROW)
TAG_STATS_FULL = "_pk_pgm_bispec"

# --- FoB / FoM ---
PARAM_NAMES_FOB = ["omega_cold", "sigma8_cold", "b1"]
PARAM_NAMES_FOB_S8XB1 = ["omega_cold", "sigma8_cold", "sigma8_cold_x_b1"]
FOB_KEYS = ["omega_m", "sigma8", "b1"]
FOB_KEYS_S8XB1 = ["omega_m", "sigma8", "sigma8_x_b1"]
PARAMS_TRACK = {
    "omega_m": "omega_cold",
    "sigma8": "sigma8_cold",
    "b1": "b1",
}
FOB_LABELS = {
    "omega_m": r"$\Omega_\mathrm{m}$",
    "sigma8": r"$\sigma_8$",
    "b1": r"$b_1$",
    "sigma8_x_b1": r"$\sigma_8 b_1$",
}
_CHI2_PPF_1SIG = 0.682689492137
FOB_RIDGE = 1e-8
FOB3_YLABEL = r"FoB($\Omega_m$, $\sigma_8$, $b_1$)"
FOB3_YLABEL_S8XB1 = r"FoB($\Omega_m$, $\sigma_8$, $\sigma_8 b_1$)"
FOM3_YLABEL = r"FoM($\Omega_m$, $\sigma_8$, $b_1$)"
FOM_FULL_YLABEL = r"FoM(all params)"
FOM_MARG_LABELS = {
    "omega_m": r"FoM($\Omega_\mathrm{m}$)",
    "sigma8": r"FoM($\sigma_8$)",
    "b1": r"FoM($b_1$)",
}

# --- Fig 8 scale dependence (P_gg fixed at KMAX_PK); x = cut label (all bins' top edges <= x) ---
TAGS_KMAX_KPGM = TAGS_CUTS_KPGM
TAGS_KMAX_KB = TAGS_CUTS_KB
STAT_COMBOS_SCALE = [
    (["pk", "pgm"], COLORS_FID[1]),
    (["pk", "bispec"], COLORS_FID[2]),
    (["pk", "pgm", "bispec"], COLORS_FID[3]),
]

# --- Fig 9 overall k_max (x = cut label, as in fig 8; no-cut point not plotted) ---
K_OVERALL = list(data_loader.K_CUTS)
STAT_COMBOS_OVERALL = [
    (list(stats), COLORS_FID[i]) for i, (stats, _) in enumerate(FIDUCIAL_CONFIGS)
]
# each statistic stops at its own fiducial cut; dashed lines mark the caps that fall inside the plotted range
KCUTS_OVERALL_CAP_LINES = sorted({c for st, c in KCUT_FID_OVERALL_CAPS.items() if st != "pk" and c < max(K_OVERALL)})
# only the bispectrum limit is stated: P_gm's fiducial cut equals P_gg's (0.37), the top of the range (user, 2026-12-08)
KMAX_OVERALL_XLABEL = "\n".join([
    r"$k_{\mathrm{max}}^{\mathrm{all}}\,[h/\mathrm{Mpc}]$",
    rf"($k_{{\mathrm{{max}}}}^{{B}} = \min(k_{{\mathrm{{max}}}}^{{\mathrm{{all}}}},\,{KCUT_FID_OVERALL_CAPS['bispec']:.2f})$)",
])
KMAX_XLIM = (0.09, 0.385)  # shared by fig 8 / 9

# --- Fig 10 / 11 convergence ---
n_cosmo_arr = [500, 1000, 2000, 4000, 6000, 8000, 10000]
bx_arr = [1, 2, 4, 8, 16, 32]
N_COVERAGE = 1000
# Coverage rows used on the convergence grid (2026-11-23: inner500 for every grid point; the full 1000 rows are run
# only for the fiducial networks). None = all N_COVERAGE rows.
CONV_COVERAGE_SUBSET = "inner500"
NCOSMO_ALPHA_LO, NCOSMO_ALPHA_HI = 0.15, 1.0
XLABEL_NSIMS = r"$N_\mathrm{train}$ ($= N_\mathrm{cosmo} \times N_\mathrm{bias}$)"
STATISTICS_FULL_CONV = ["pk", "pgm", "bispec"]
TAG_MASKS_FULL_CONV = fiducial_mask_for_statistics(STATISTICS_FULL_CONV)

# --- Appendix A (9-8 A1 style) ---
COLOR_INDIV_MEANS = "black"       # optional: distribution of posterior means
COLOR_RECENTERED = "#8B5A2B"      # brown: recentered pooled + mean-of-means mark
COLOR_RAND = "#8C8C8C"            # grey: random individual posteriors
LW_MEAN_A = 1.2
LW_RECENTERED_A = 1.2  # match mean / 2D contour outline weight
LW_RAND_A = 0.5
LW_MEAN_MARK_A = 1.0              # vertical line for θ̄ / mean-of-means
LW_CONTOUR_A = LW_MEAN_A  # alias
N_RAND_A = 5
SMOOTH_MEANS = 0
BINS_MEANS = 12
KDE_MEANS = True
K_PER_OBS = 500
EXTENTS_A = {
    "omega_cold": [0.25, 0.37],
    "sigma8_cold": [0.75, 0.88],
    "b1": [0.35, 0.60],
}
LABEL_MEAN_A = "inference on mean data vector"
LABEL_INDIV_A = "distribution of means of indiv. posteriors"
LABEL_MEAN_OF_MEANS_A = "mean of individual posterior means"
LABEL_MEAN_INF_A = "mean of inference-on-mean"
LABEL_RECENTERED_A = "recentered, pooled 1000 posteriors"
LABEL_RAND_A = rf"{N_RAND_A} random indiv. posteriors"
# Corner legend: left into mid-figure empty triangle, slightly high.
LOC_LEGEND_A = (1.1, 1.02)


# =============================================================================
# Internal helpers (setup, cache, save, FoB/FoM, ensemble load, etc.)
# =============================================================================

def get_stat_label_short(statistics):
    # Display order: Pgg, Pgm, Bggg (independent of tag / file-name order).
    order = {"pk": 0, "pgm": 1, "bispec": 2}
    stats = sorted(statistics, key=lambda s: order.get(s, 99))
    return " + ".join(STAT_LABELS_SHORT[s] for s in stats)


def load_or_build(name, builder, *, overwrite=None):
    """Load pickle from CACHE_DIR if present; else run builder(), save, and return.

    Set OVERWRITE_CACHE=True (or pass overwrite=True) to force a rebuild.
    """
    if "_partial" in name:  # built from a partial ensemble (eku.ALLOW_PARTIAL_ENSEMBLES): never cached
        print(f"Partial-ensemble build, not cached: {name}")
        return builder()
    if overwrite is None:
        overwrite = OVERWRITE_CACHE
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{name}.pkl"
    if path.is_file() and not overwrite:
        print(f"Loaded cache: {path}")
        with open(path, "rb") as f:
            return pickle.load(f)
    obj = builder()
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Wrote cache: {path}")
    return obj


def save_figure(fig, name, ext=None):
    """Save figure to FIG_DIR and FIG_DIR_LATEST; skip if exists and OVERWRITE_FIGURES is False."""
    if not SAVE_FIGURES:
        return
    if ext is None:
        ext = FIG_EXT
    filename = f"{name}.{ext}"
    paths_out = [FIG_DIR / filename, FIG_DIR_LATEST / filename]
    if any(p.exists() for p in paths_out) and not OVERWRITE_FIGURES:
        print(f"Skipping save (exists, overwrite=False): {filename}")
        return
    # Ensure artists are drawn; opaque white avoids blank/black PNGs from transparent bg.
    fig.canvas.draw_idle()
    for path in paths_out:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", facecolor="white", edgecolor="none")
        print(f"Saved: {path}")


def setup_fiducial_inference():
    tags_inf, labels, colors, _ = utils_plot.setup_inference_tags(
        data_mode=data_mode,
        tag_params=TAG_PARAMS_TRAIN,
        tag_biasparams=TAG_BIASPARAMS_TRAIN,
        statistics_arr=STATISTICS_ARR_FID,
        bx=bx,
        tag_noise=TAG_NOISE_TRAIN,
        tag_reparam=tag_reparam,
        n_train=n_train,
        tags_mask=TAGS_MASK_FID,
    )
    tags_inf = [t + best_tag(TAG_SWEEP, None, s) for t, s in zip(tags_inf, STATISTICS_ARR_FID)]
    labels = [get_stat_label_short(s) for s in STATISTICS_ARR_FID]
    return tags_inf, labels, list(COLORS_FID)


def sample_fn(tag_inf, tag_test):
    return dir_sbi / f"sbi{tag_inf}" / f"samples_test{tag_test}_pred.npy"


def samples_exist(tags_inf, tags_test):
    return [sample_fn(ti, tt).exists() for ti, tt in zip(tags_inf, tags_test)]


def _ensemble_samples_for(statistics, mask, *, test_mode="shame", tag_mock=TAG_MOCK_SHAME, n_total=N_ENSEMBLE_DRAWS,
                          k_members=None):
    """Equal-weight K-member mixture + param_names from member 0 (k_members=None → N_ENSEMBLE_K)."""
    samples, missing = load_ensemble_member_samples(
        statistics, mask,
        test_mode=test_mode, tag_mock=tag_mock,
        k_members=k_members or N_ENSEMBLE_K, n_total=n_total,
    )
    if samples is None:
        return None, None, "; ".join(missing)
    fn_pn = model_dir(statistics, mask, 0) / "param_names.txt"
    if not fn_pn.is_file():
        return None, None, f"missing param_names: {fn_pn}"
    return samples, list(np.loadtxt(fn_pn, dtype=str)), None


def ensemble_samples_exist(*, test_mode="shame", tag_mock=TAG_MOCK_SHAME):
    """True per fiducial combo if all K member sample files exist for this test."""
    keep = []
    for statistics, mask in zip(STATISTICS_ARR_FID, TAGS_MASK_FID):
        ok = True
        for nth in range(N_ENSEMBLE_K):
            path = member_samples_path(
                statistics, mask, nth, test_mode=test_mode, tag_mock=tag_mock,
            )
            if not path.is_file():
                ok = False
                break
        keep.append(ok)
    return keep


def load_fiducial_ensemble_samples_list(*, test_mode="shame", tag_mock=TAG_MOCK_SHAME, n_total=None):
    """Build samples_list / labels / colors / tags for plot_contours_inf (n_total default CONTOUR_N_DRAWS)."""
    n_total = n_total or CONTOUR_N_DRAWS
    samples_list, labels, colors, tags_inf, keep_idx = [], [], [], [], []
    for i, ((statistics, mask), color) in enumerate(zip(FIDUCIAL_CONFIGS, COLORS_FID)):
        samples, param_names, err = _ensemble_samples_for(
            statistics, mask, test_mode=test_mode, tag_mock=tag_mock,
            n_total=n_total,
        )
        if samples is None:
            print(f"  ensemble missing [{get_stat_label_short(statistics)}]: {err}")
            continue
        if samples.ndim == 3:
            samples = samples[:, 0, :]
        samples_list.append((samples, list(param_names)))
        labels.append(get_stat_label_short(statistics))
        colors.append(color)
        tags_inf.append(f"_ens_top{N_ENSEMBLE_K}_{'_'.join(statistics)}{mask}")
        keep_idx.append(i)
    return samples_list, labels, colors, tags_inf, keep_idx


def setup_fixed_mean_test():
    tags_inf, labels, colors = setup_fiducial_inference()
    cosmo_vary, bias_vary, param_vary = utils_plot.load_training_params(
        TAG_PARAMS_TRAIN, TAG_BIASPARAMS_TRAIN, bx=bx,
    )
    tag_stats_arr = [f'_{"_".join(s)}' for s in STATISTICS_ARR_FID]
    tags_test = utils_plot.setup_test_tags(
        data_mode=data_mode,
        tag_params_test=TAG_PARAMS_TEST_FIXED,
        tags_biasparams_test=TAG_BIASPARAMS_TEST_FIXED,
        tag_stats_arr=tag_stats_arr,
        tag_noise_test=TAG_NOISE_TEST_FIXED,
        tag_datagen_test=TAG_DATAGEN_TEST_MEAN,
        tags_mask_test=TAGS_MASK_FID,
    )
    keep = samples_exist(tags_inf, tags_test)
    theta = data_loader.load_theta_test(
        TAG_PARAMS_TEST_FIXED,
        TAG_BIASPARAMS_TEST_FIXED,
        cosmo_param_names_vary=cosmo_vary,
        bias_param_names_vary=bias_vary,
    )
    theta_obs = theta[idx_obs] if theta.ndim == 2 else theta
    idxs_zoom = [param_vary.index(pn) for pn in PARAM_NAMES_ZOOM]
    return tags_inf, labels, colors, tags_test, keep, theta_obs, theta_obs[idxs_zoom], param_vary


def setup_coverage_test():
    tags_inf, labels, colors = setup_fiducial_inference()
    cosmo_vary, bias_vary, param_vary = utils_plot.load_training_params(
        TAG_PARAMS_TRAIN, TAG_BIASPARAMS_TRAIN, bx=bx,
    )
    tag_stats_arr = [f'_{"_".join(s)}' for s in STATISTICS_ARR_FID]
    tags_test = utils_plot.setup_test_tags(
        data_mode=data_mode,
        tag_params_test=TAG_PARAMS_TEST_COV,
        tags_biasparams_test=TAG_BIASPARAMS_TEST_COV,
        tag_stats_arr=tag_stats_arr,
        tag_noise_test=TAG_NOISE_TEST_COV,
        tag_datagen_test="",
        tags_mask_test=TAGS_MASK_FID,
    )
    keep = samples_exist(tags_inf, tags_test)
    return tags_inf, labels, colors, tags_test, keep, cosmo_vary, bias_vary, param_vary


def setup_shame_test():
    tags_inf, labels, colors = setup_fiducial_inference()
    cosmo_vary, bias_vary, param_vary = utils_plot.load_training_params(
        TAG_PARAMS_TRAIN, TAG_BIASPARAMS_TRAIN, bx=bx,
    )
    tag_stats_arr = [f'_{"_".join(s)}' + m for s, m in zip(STATISTICS_ARR_FID, TAGS_MASK_FID)]
    tags_test = utils_plot.setup_shame_mock_test_tags(
        tag_stats_arr=tag_stats_arr,
        data_mode_test=DATA_MODE_TEST_SHAME,
        tag_mock=TAG_MOCK_SHAME,
    )
    keep = samples_exist(tags_inf, tags_test)
    theta_dict = data_loader.load_params_ood(DATA_MODE_TEST_SHAME, TAG_MOCK_SHAME)
    theta_obs_full = np.array([theta_dict.get(pn, np.nan) for pn in param_vary])
    idxs_zoom = [param_vary.index(pn) for pn in PARAM_NAMES_ZOOM]
    return tags_inf, labels, colors, tags_test, keep, param_vary, theta_obs_full[idxs_zoom]


def plot_fiducial_contours(
    tags_inf, labels, colors, tags_test, keep, theta_show, *,
    extents=None, add_truth=True, save_name=None,
    param_names=None, unreparameterize=True,
    fontsize_legend=FONTSIZE_LEGEND,
    legend_location=None,
    legend_loc=None,
    loc_legend=LOC_LEGEND,
    samples_list=None,
    title=None,
):
    """Contour overlay. If samples_list is given, tags are only labels (ensemble path)."""
    if samples_list is not None:
        n = len(samples_list)
        if n == 0:
            print("No samples on disk for fiducial contours")
            return
        fig = plotter.plot_contours_inf(
            param_names=param_names or PARAM_NAMES_ZOOM,
            idx_obs=idx_obs,
            theta_obs_true=theta_show,
            inf_methods=["sbi"] * n,
            tags_inf=tags_inf,
            tags_test=[""] * n,
            colors=colors,
            labels=labels,
            title=title,
            extents=extents or extents_mid,
            figsize=_corner_figsize(param_names or PARAM_NAMES_ZOOM),
            fontsize_legend=fontsize_legend,
            legend_location=legend_location,
            legend_loc=legend_loc,
            loc_legend=loc_legend,
            unreparameterize=unreparameterize,
            add_truth=add_truth,
            samples_list=samples_list,
            **_contour_smoothing(n),
            show=False,
        )
    else:
        idxs = [i for i, k in enumerate(keep) if k]
        if not idxs:
            print("No samples on disk for fiducial contours")
            for i, k in enumerate(keep):
                if not k:
                    print(f"  missing: {sample_fn(tags_inf[i], tags_test[i])}")
            return
        fig = plotter.plot_contours_inf(
            param_names=param_names or PARAM_NAMES_ZOOM,
            idx_obs=idx_obs,
            theta_obs_true=theta_show,
            inf_methods=["sbi"] * len(idxs),
            tags_inf=[tags_inf[i] for i in idxs],
            tags_test=[tags_test[i] for i in idxs],
            colors=[colors[i] for i in idxs],
            labels=[labels[i] for i in idxs],
            title=title,
            extents=extents or extents_mid,
            figsize=_corner_figsize(param_names or PARAM_NAMES_ZOOM),
            fontsize_legend=fontsize_legend,
            legend_location=legend_location,
            legend_loc=legend_loc,
            loc_legend=loc_legend,
            unreparameterize=unreparameterize,
            add_truth=add_truth,
            **_contour_smoothing(len(idxs)),
            show=False,
        )
    if save_name is not None and fig is not None:
        save_figure(fig, save_name)
    plt.show()


def plot_fiducial_ensemble_contours(
    *, test_mode="cvmean", tag_mock=TAG_MOCK_SHAME, theta_show=None,
    extents=None, save_name=None, param_names=None, unreparameterize=True,
    fontsize_legend=FONTSIZE_LEGEND, legend_location=None, legend_loc=None,
    loc_legend=LOC_LEGEND, title=None,
):
    """Multi-stat corner from equal-weight K=3 ensemble mixtures."""
    samples_list, labels, colors, tags_inf, _ = load_fiducial_ensemble_samples_list(
        test_mode=test_mode, tag_mock=tag_mock,
    )
    if not samples_list:
        print(f"No ensemble samples for fiducial contours ({test_mode})")
        return
    plot_fiducial_contours(
        tags_inf, labels, colors, [""] * len(tags_inf), [True] * len(tags_inf),
        theta_show, extents=extents, save_name=save_name, param_names=param_names,
        unreparameterize=unreparameterize, fontsize_legend=fontsize_legend,
        legend_location=legend_location, legend_loc=legend_loc, loc_legend=loc_legend,
        samples_list=samples_list, title=title,
    )


def stats_summary(arr):
    return (
        np.nanmedian(arr, axis=0),
        np.nanpercentile(arr, 1, axis=0),
        np.nanpercentile(arr, 16, axis=0),
        np.nanpercentile(arr, 84, axis=0),
        np.nanpercentile(arr, 99, axis=0),
    )


def plot_stat_band(ax, x, median, p1, p16, p84, p99, color, *, with_labels=True):
    # Median first for legend order; zorder keeps the line above the bands.
    lab_med = "training set median" if with_labels else None
    lab_1684 = "16–84%" if with_labels else None
    lab_199 = "1–99%" if with_labels else None
    ax.plot(x, median, color=color, label=lab_med, zorder=3)
    ax.fill_between(x, p16, p84, color=color, alpha=0.35, label=lab_1684, zorder=2)
    ax.fill_between(x, p1, p99, color=color, alpha=0.18, label=lab_199, zorder=1)


def _nbar_shades(hex_base):
    """Light → mid → dark for increasing n̄ (blend toward white / base / black)."""
    rgb = np.array(mcolors.to_rgb(hex_base))
    return [
        mcolors.to_hex(0.42 * rgb + 0.58 * np.ones(3)),
        mcolors.to_hex(rgb),
        mcolors.to_hex(0.42 * rgb + 0.58 * np.zeros(3)),
    ]


def fob_chi2_sqrt_limit(ndims):
    return float(np.sqrt(chi2.ppf(_CHI2_PPF_1SIG, int(ndims))))


def compute_fob(
    theta_pred_row, cov, param_names, theta_true, param_vary,
    *,
    param_names_fob=None,
    fob_keys=None,
):
    """FoB in (ω_c, σ8, b1) physical space by default, or (ω_c, σ8, σ8×b1) reparam space."""
    param_names_fob = list(param_names_fob or PARAM_NAMES_FOB)
    fob_keys = list(fob_keys or FOB_KEYS)
    names = list(param_names)
    tp = np.asarray(theta_pred_row, dtype=float)
    cov_arr = np.asarray(cov, dtype=float)
    theta_true = np.asarray(theta_true, dtype=float)
    use_s8xb1 = "sigma8_cold_x_b1" in param_names_fob

    if use_s8xb1:
        # FoB in NPE training coordinates (already reparametrized samples).
        if not ui.has_reparameterized_sigma8_columns(names):
            raise ValueError(
                "FoB(σ8×b1) requires reparameterized samples with sigma8_cold_x_b1"
            )
        theta_true_rep, names_rep = ui.reparameterize_theta(theta_true, param_vary)
        names_rep = list(names_rep)
        true_vec = np.array(
            [float(theta_true_rep[names_rep.index(pn)]) for pn in names], dtype=float,
        )
        true_fob = np.array(
            [true_vec[names.index(pn)] for pn in param_names_fob], dtype=float,
        )
        mu = np.array(
            [float(tp[names.index(pn)]) for pn in param_names_fob], dtype=float,
        )
        idx_fob = [names.index(pn) for pn in param_names_fob]
    else:
        # FoB in physical (ω_c, σ8, b1); unreparameterize if needed.
        if ui.has_reparameterized_sigma8_columns(names):
            theta_true_rep, names_rep = ui.reparameterize_theta(theta_true, param_vary)
            names_rep = list(names_rep)
            true_aligned = np.array(
                [float(theta_true_rep[names_rep.index(pn)]) for pn in names], dtype=float,
            )
            tp_u, tt_u, cov_u, names_u = ui.unreparameterize_prediction_block(
                tp[None, :], true_aligned[None, :], names, covs_per_sample=cov_arr[None, :, :],
            )
            tp, true_vec, cov_arr, names = tp_u[0], tt_u[0], cov_u[0], list(names_u)
        else:
            names_phys = list(param_vary)
            true_vec = np.array(
                [float(theta_true[names_phys.index(pn)]) for pn in names], dtype=float,
            )

        true_fob = np.array([true_vec[names.index(pn)] for pn in param_names_fob], dtype=float)
        mu = np.array([float(tp[names.index(pn)]) for pn in param_names_fob], dtype=float)
        idx_fob = [names.index(pn) for pn in param_names_fob]

    cov_sub = cov_arr[np.ix_(idx_fob, idx_fob)] + FOB_RIDGE * np.eye(len(idx_fob))
    fob = {}
    for key, i in zip(fob_keys, range(len(fob_keys))):
        sig = np.sqrt(cov_sub[i, i])
        fob[key] = abs(mu[i] - true_fob[i]) / sig if sig > 0 else np.nan
    diff = mu - true_fob
    sign, logdet = np.linalg.slogdet(cov_sub)
    cov_inv = np.linalg.inv(cov_sub) if sign > 0 else np.linalg.pinv(cov_sub)
    fob3 = float(np.sqrt(diff @ cov_inv @ diff))
    return fob, fob3


def compute_fom_key_block(cov, param_names, theta_pred_row=None):
    """FoM in physical (ω_c, σ8, b1) space; unreparameterizes cov if needed."""
    names = list(param_names)
    cov_arr = np.asarray(cov, dtype=float)
    if ui.has_reparameterized_sigma8_columns(names):
        if theta_pred_row is None:
            raise ValueError("theta_pred_row required to unreparameterize FoM covariance")
        tp = np.asarray(theta_pred_row, dtype=float)
        cov_arr = ui.scale_covariance_unreparameterize_approx(cov_arr, names, theta_row=tp)
        _, names = ui.unreparameterize_theta(tp, names)
        names = list(names)
    idx_fob = [names.index(pn) for pn in PARAM_NAMES_FOB]
    cov_sub = cov_arr[np.ix_(idx_fob, idx_fob)]
    fom_marg = {}
    for key, i in zip(FOB_KEYS, range(len(FOB_KEYS))):
        sig = np.sqrt(cov_sub[i, i])
        fom_marg[key] = 1.0 / sig if sig > 0 else np.nan
    det = np.linalg.det(cov_sub)
    fom_3d = 1.0 / np.sqrt(det) if det > 0 else np.nan
    return fom_marg, float(fom_3d)


# --- Scale / FoB helpers ---

def kmax_kb_numeric(tag_kb):
    k = data_loader.parse_kcut("bispec", tag_kb)
    return data_loader.K_NO_CUT if k is None else k


def kmax_kpgm_numeric(tag_kpgm):
    k = data_loader.parse_kcut("pgm", tag_kpgm)
    return data_loader.K_NO_CUT if k is None else k


def _with_fixed_kp(mask_suffix):
    """Prepend the fiducial P_gg cut to kb/kpgm (or empty) suffixes.

    Note: ``_kpgm*`` also starts with ``_kp`` as a string prefix — match ``_kp``
    only when it is the Pk cut tag (``_kp0.`` / ``_kp`` alone), not ``_kpgm``.
    """
    if mask_suffix == "_kp" or mask_suffix.startswith("_kp0") or mask_suffix.startswith("_kp1"):
        return mask_suffix
    return data_loader.kcut_tag("pk", KMAX_PK) + mask_suffix


def _mask_candidates_kb(tag_kb):
    # pk+bispec: joined fiducial _kp + _kb*
    return [_with_fixed_kp(tag_kb)]


def _joined_kb_kpgm(tag_kb, tag_kpgm):
    return _with_fixed_kp(f"{tag_kpgm}{tag_kb}")   # mask order follows pk, pgm, bispec


def _joint_mask_candidates(tag_kb, tag_kpgm):
    return [_joined_kb_kpgm(tag_kb, tag_kpgm)]


def _shame_samples_path(statistics_row, tag_mask, tag_mock=TAG_MOCK_SHAME):
    """K=3 ensemble mixture for SHAMe OOD (equal-weight)."""
    return _ensemble_samples_for(
        statistics_row, tag_mask, test_mode="shame", tag_mock=tag_mock,
    )


def load_shame_fob3(
    statistics_row, tag_mask, tag_mock=TAG_MOCK_SHAME,
    *, param_names_fob=None, fob_keys=None,
):
    """Return (fob3, None) on success, or (None, reason) if missing/invalid."""
    if param_names_fob is None:
        param_names_fob = getattr(load_shame_fob3, "_param_names_fob", None)
    if fob_keys is None:
        fob_keys = getattr(load_shame_fob3, "_fob_keys", None)
    cosmo_vary, bias_vary, param_vary = utils_plot.load_training_params(
        TAG_PARAMS_TRAIN, TAG_BIASPARAMS_TRAIN, bx=bx,
    )
    samples, param_names, path_err = _shame_samples_path(
        statistics_row, tag_mask, tag_mock=tag_mock,
    )
    if samples is None:
        return None, path_err
    # Timeout placeholders are all-NaN finals — treat as missing so the
    # scale sweep does not silently drop points below the first finite k_max.
    if not np.isfinite(samples).any():
        return None, f"all-NaN samples (mask={tag_mask!r}, mock={tag_mock!r})"
    if samples.ndim == 2:
        samples = samples[:, np.newaxis, :]
    if param_names_fob is not None and "sigma8_cold_x_b1" in param_names_fob:
        theta_pred = np.mean(samples[:, 0, :], axis=0)
        cov = np.cov(samples[:, 0, :].T)
    else:
        theta_pred, cov, param_names = ui.physical_moments_from_samples(samples[:, 0, :], param_names)
    theta_phys = data_loader.load_theta_ood(
        DATA_MODE_TEST_SHAME,
        tag_mock,
        cosmo_param_names_vary=cosmo_vary,
        bias_param_names_vary=bias_vary,
    )
    _, fob3 = compute_fob(
        theta_pred, cov, param_names, theta_phys, param_vary,
        param_names_fob=param_names_fob, fob_keys=fob_keys,
    )
    if fob3 is None or not np.isfinite(fob3):
        return None, f"non-finite FoB3 (mask={tag_mask!r}, mock={tag_mock!r})"
    return fob3, None


def _try_load_shame_fob3(
    statistics_row, mask_candidates, tag_mock=TAG_MOCK_SHAME,
    *, param_names_fob=None, fob_keys=None,
):
    reasons = []
    for tag_mask in mask_candidates:
        val, reason = load_shame_fob3(
            statistics_row, tag_mask, tag_mock=tag_mock,
            param_names_fob=param_names_fob, fob_keys=fob_keys,
        )
        if val is not None:
            return val, None
        reasons.append(f"{tag_mask!r}: {reason}")
    return None, reasons


def _report_missing_fob3(panel_title, statistics_row, tag_mock, kmax, reasons):
    label = get_stat_label_short(statistics_row)
    detail = "; ".join(reasons) if reasons else "unknown"
    print(
        f"MISSING FoB3 point | panel={panel_title} | stats={label} | "
        f"nbar={tag_mock} | k_max={kmax} | tried: {detail}"
    )


def _sweep_bispec_fob3(
    statistics_row, *, tag_kpgm_fixed=FIDUCIAL_MASKS["pgm"], tag_mock=TAG_MOCK_SHAME,
    report_missing=False,
):
    xs, ys = [], []
    panel_title = f"bispec sweep (PGM kmax={KCUT_FID_PGM:.2f} fixed)"
    for tag_kb in TAGS_KMAX_KB:
        if "bispec" in statistics_row:
            if "pgm" in statistics_row:
                candidates = _joint_mask_candidates(tag_kb, tag_kpgm_fixed)
            else:
                candidates = _mask_candidates_kb(tag_kb)
        else:
            candidates = [_with_fixed_kp(tag_kpgm_fixed)]
        val, reasons = _try_load_shame_fob3(
            statistics_row, candidates, tag_mock=tag_mock,
        )
        kmax = kmax_kb_numeric(tag_kb)
        if val is None:
            if report_missing:
                _report_missing_fob3(panel_title, statistics_row, tag_mock, kmax, reasons)
            continue
        xs.append(kmax)
        ys.append(val)
    return np.array(xs), np.array(ys)


def _sweep_pgm_fob3(
    statistics_row, *, tag_kb_fixed=FIDUCIAL_MASKS["bispec"], tag_mock=TAG_MOCK_SHAME,
    report_missing=False,
):
    xs, ys = [], []
    panel_title = f"PGM sweep (bispec kmax={KCUT_FID_B:.2f} fixed)"
    for tag_kpgm in TAGS_KMAX_KPGM:
        if "pgm" in statistics_row:
            if "bispec" in statistics_row:
                candidates = _joint_mask_candidates(tag_kb_fixed, tag_kpgm)
            else:
                candidates = [_with_fixed_kp(tag_kpgm)]
        else:
            candidates = _mask_candidates_kb(tag_kb_fixed)
        val, reasons = _try_load_shame_fob3(
            statistics_row, candidates, tag_mock=tag_mock,
        )
        kmax = kmax_kpgm_numeric(tag_kpgm)
        if val is None:
            if report_missing:
                _report_missing_fob3(panel_title, statistics_row, tag_mock, kmax, reasons)
            continue
        xs.append(kmax)
        ys.append(val)
    return np.array(xs), np.array(ys)


def _sweep_joint_fob3(
    statistics_row, *, tag_mock=TAG_MOCK_SHAME, report_missing=False,
):
    """Shared k_max sweep: k_B = k_Pgm = k (Pgg fixed at KMAX_PK).

    Two-statistic combos sweep the one cut they include; the full combo sets
    both equal.
    """
    xs, ys = [], []
    panel_title = "joint sweep (k_B = k_Pgm)"
    for tag_kb, tag_kpgm in zip(TAGS_KMAX_KB, TAGS_KMAX_KPGM):
        has_b, has_pgm = "bispec" in statistics_row, "pgm" in statistics_row
        if has_b and has_pgm:
            candidates = _joint_mask_candidates(tag_kb, tag_kpgm)
        elif has_b:
            candidates = _mask_candidates_kb(tag_kb)
        elif has_pgm:
            candidates = [_with_fixed_kp(tag_kpgm)]
        else:
            return np.array([]), np.array([])
        val, reasons = _try_load_shame_fob3(
            statistics_row, candidates, tag_mock=tag_mock,
        )
        kmax = kmax_kb_numeric(tag_kb)
        if val is None:
            if report_missing:
                _report_missing_fob3(panel_title, statistics_row, tag_mock, kmax, reasons)
            continue
        xs.append(kmax)
        ys.append(val)
    return np.array(xs), np.array(ys)


def _constant_fob3_on_sweep(
    statistics_row, *, bispec_sweep, tag_mock=TAG_MOCK_SHAME, report_missing=False,
):
    """FoB3 for combos that do not vary along the swept k_max axis."""
    if bispec_sweep and statistics_row == ["pk", "pgm"]:
        candidates = [fiducial_mask_for_statistics(["pk", "pgm"])]
        panel_title = "bispec sweep (constant Pgg+Pgm)"
        kmax = KCUT_FID_B
    elif not bispec_sweep and statistics_row == ["pk", "bispec"]:
        candidates = [fiducial_mask_for_statistics(["pk", "bispec"])]
        panel_title = "PGM sweep (constant Pgg+Bggg)"
        kmax = KCUT_FID_PGM
    else:
        return None
    val, reasons = _try_load_shame_fob3(
        statistics_row, candidates, tag_mock=tag_mock,
    )
    if val is None and report_missing:
        _report_missing_fob3(panel_title, statistics_row, tag_mock, kmax, reasons)
    return val


def load_ensemble_fom_marg(
    statistics_row, tag_mask, param_key, *, test_mode="shame", tag_mock=TAG_MOCK_SHAME, k_members=None,
):
    """Marginal FoM for one key in FOB_KEYS (omega_m / sigma8 / b1)."""
    samples, param_names, path_err = _ensemble_samples_for(
        statistics_row, tag_mask, test_mode=test_mode, tag_mock=tag_mock, k_members=k_members,
    )
    if samples is None:
        return None, path_err
    if samples.ndim == 2:
        samples = samples[:, np.newaxis, :]
    if not np.isfinite(samples).any():
        return None, f"all-NaN samples (mask={tag_mask!r}, mode={test_mode})"
    theta_pred, cov, param_names = ui.physical_moments_from_samples(samples[:, 0, :], param_names)
    fom_marg, _ = compute_fom_key_block(cov, param_names, theta_pred_row=theta_pred)
    val = fom_marg.get(param_key)
    if val is None or not np.isfinite(val):
        return None, f"non-finite FoM({param_key!r}) (mask={tag_mask!r}, mode={test_mode})"
    return float(val), None


def _overall_kmax_fom_marg_ensemble(
    statistics_row, param_key, *, test_mode="shame", tag_mock=TAG_MOCK_SHAME, report_missing=False,
    k_members=None,
):
    xs, ys = [], []
    for k in K_OVERALL:
        tag_mask = overall_k_mask(statistics_row, k)
        val, reason = load_ensemble_fom_marg(
            statistics_row, tag_mask, param_key, test_mode=test_mode, tag_mock=tag_mock,
            k_members=k_members,
        )
        if val is None:
            if report_missing:
                print(
                    f"MISSING FoM | overall kmax ensemble | param={param_key} | "
                    f"stats={get_stat_label_short(statistics_row)} | {tag_mock} | k={k} | {reason}"
                )
            continue
        xs.append(k)
        ys.append(val)
    return np.array(xs), np.array(ys)


# --- Convergence helpers ---

def build_tag_inf_conv(bx_val, n_cosmo_val, statistics, tag_masks, *, nth=0):
    tag_stats = f"_{'_'.join(statistics)}"
    base = (
        f"_{data_mode}{tag_stats}{tag_masks}{TAG_PARAMS_TRAIN}"
        f"{TAG_BIASPARAMS_TRAIN}{TAG_NOISE_TRAIN}{tag_reparam}"
        f"_bx{bx_val}_ntrain{n_cosmo_val}{best_tag(TAG_SWEEP, None, statistics)}"
    )
    tags_mask = eku.parse_mask_to_tags_mask(statistics, tag_masks)
    return f"{base}{eku.member_suffix(nth, statistics, tags_mask, bx=bx_val, n_train=n_cosmo_val)}"


def build_tag_test_conv(statistics, tag_masks):
    tag_stats = f"_{'_'.join(statistics)}"
    return (
        f"_{data_mode}{tag_stats}{tag_masks}"
        f"{TAG_PARAMS_TEST_COV}{TAG_BIASPARAMS_TEST_COV}{TAG_NOISE_TEST_COV}"
        + (f"_{CONV_COVERAGE_SUBSET}" if CONV_COVERAGE_SUBSET else "")
    )


def conv_coverage_idxs():
    """Coverage-set row indices of CONV_COVERAGE_SUBSET (None = all rows)."""
    if not CONV_COVERAGE_SUBSET:
        return None
    return np.load(REPO_ROOT / "data" / "params" / f"idxs_obs{TAG_PARAMS_TEST_COV}_{CONV_COVERAGE_SUBSET}.npy")


def _coverage_samples_path(tag_inf, tag_test):
    """Return (path, kind) with kind in {'done', 'inprogress'}, or (None, None)."""
    base = dir_sbi / f"sbi{tag_inf}"
    fn = base / f"samples_test{tag_test}_pred.npy"
    if fn.is_file():
        return fn, "done"
    fn_ip = base / f"samples_test{tag_test}_pred_inprogress.npy"
    if fn_ip.is_file():
        return fn_ip, "inprogress"
    return None, None


def _load_ensemble_coverage_3d(statistics, tag_masks, *, bx_val=None, n_cosmo_val=None, k_members=None):
    """Load coverage chains: the K-member mix; with eku.ALLOW_PARTIAL_ENSEMBLES, the leading members that exist
    (top 1, top 1+2; logged in eku.PARTIAL_LOG).

    Uses ``*_pred.npy`` when present, else ``*_pred_inprogress.npy``. Metrics are
    computed on finite (non-NaN) obs only, so partial in-progress runs can be plotted.
    Returns (samples_3d, param_names, info_kind) or (None, None, reason).
    """
    if bx_val is None:
        bx_val = bx
    if n_cosmo_val is None:
        n_cosmo_val = n_train
    if k_members is None:
        k_members = N_ENSEMBLE_K
    tag_test = build_tag_test_conv(statistics, tag_masks)
    arrays = []
    kinds = []
    for nth in range(k_members):
        tag_inf = build_tag_inf_conv(bx_val, n_cosmo_val, statistics, tag_masks, nth=nth)
        fn, kind = _coverage_samples_path(tag_inf, tag_test)
        if fn is None:
            break  # leading members only
        arr = np.load(fn)
        if arr.ndim == 2:
            arr = arr[:, np.newaxis, :]
        if not np.isfinite(arr).any():
            break
        arrays.append(arr)
        kinds.append(kind)
    tag_inf0 = build_tag_inf_conv(bx_val, n_cosmo_val, statistics, tag_masks, nth=0)
    if not arrays:
        return None, None, f"no coverage samples for {tag_inf0}"
    if len(arrays) < k_members:
        if not eku.ALLOW_PARTIAL_ENSEMBLES:
            return None, None, f"only {len(arrays)}/{k_members} members have coverage samples ({tag_inf0})"
        eku.log_partial((eku.ENSEMBLE_SCHEME, "_".join(statistics), tag_masks, "coverage-grid",
                         f"n{n_cosmo_val}_bx{bx_val}"), len(arrays), k_members)

    n_obs = min(a.shape[1] for a in arrays)
    arrays = [a[:, :n_obs, :] for a in arrays]
    mixed = np.concatenate(arrays, axis=0) if len(arrays) > 1 else arrays[0]
    fn_pn = dir_sbi / f"sbi{tag_inf0}" / "param_names.txt"
    names = list(np.loadtxt(fn_pn, dtype=str)) if fn_pn.is_file() else None
    n_mem = len(arrays)
    ip = "inprogress" in kinds
    if k_members == 1:
        kind = "top_inprogress" if ip else "top_done"
    elif n_mem == k_members:
        kind = "ensemble_inprogress" if ip else "ensemble_done"
    elif n_mem > 1:
        kind = f"partial{n_mem}_inprogress" if ip else f"partial{n_mem}_done"
    else:
        kind = kinds[0] or "done"
    return mixed, names, kind


def _finite_sample_rows(samples_arr):
    """Indices of coverage rows with finite posterior chains (failed batches are all-NaN)."""
    if samples_arr.ndim != 3:
        raise ValueError(f"expected 3D samples, got {samples_arr.shape}")
    # Skip all-NaN obs before nanmean to avoid "Mean of empty slice" warnings.
    has_any = np.any(np.isfinite(samples_arr), axis=(0, 2))
    n_obs, n_par = samples_arr.shape[1], samples_arr.shape[2]
    theta_pred = np.full((n_obs, n_par), np.nan, dtype=float)
    if np.any(has_any):
        theta_pred[has_any] = np.nanmean(samples_arr[:, has_any, :], axis=0)
    return np.where(np.all(np.isfinite(theta_pred), axis=1))[0]


def _moments_from_samples_3d(samples_arr, param_names, *, physical=False):
    """Per-obs posterior mean and covariance.

    physical=True: exact moments in physical space (each draw unreparameterized first, see
    ui.physical_moments_from_samples); returned names are the physical names.
    """
    rows = _finite_sample_rows(samples_arr)
    npar = samples_arr.shape[2]
    if rows.size == 0:
        names_out = list(param_names)
        if physical:
            _, names_out = ui.unreparameterize_theta(np.zeros((1, npar)), list(param_names))
            names_out = list(names_out)
        return np.empty((0, npar)), np.empty((0, npar, npar)), names_out, rows
    if physical:
        moments = [ui.physical_moments_from_samples(samples_arr[:, i, :], param_names) for i in rows]
        theta_pred = np.array([m[0] for m in moments])
        covs_pred = np.array([m[1] for m in moments])
        return theta_pred, covs_pred, list(moments[0][2]), rows
    theta_pred = np.array([np.nanmean(samples_arr[:, i, :], axis=0) for i in rows])
    covs_pred = np.array([np.cov(samples_arr[:, i, :].T) for i in rows])
    return theta_pred, covs_pred, list(param_names), rows


def load_coverage_metrics(
    bx, n_cosmo, statistics, tag_masks, tag_test=None, *,
    tag_params_test=None, tag_biasparams_test=None, n_target=None, k_members=None,
):
    """
    Load FoM/FoB / MSE / delta metrics for one grid point.

    k_members: number of top models mixed for the standard coverage tag
    (default N_ENSEMBLE_K; 1 = top model only).

    tag_params_test / tag_biasparams_test select the truth vector
    (coverage LH by default; fixed-cosmo shame for CV).
    n_target: expected usable obs (N_COVERAGE for coverage/CV-sample; 1 for CV-mean).

    Returns
    -------
    row : dict or None
    info : dict with keys status, message, path, n_stored, n_cov, kind
    """
    if tag_test is None:
        tag_test = build_tag_test_conv(statistics, tag_masks)
    # the convergence-grid coverage test runs on a row subset: truth rows and the expected count follow it
    idxs_subset = conv_coverage_idxs() if tag_test == build_tag_test_conv(statistics, tag_masks) else None
    if tag_params_test is None:
        tag_params_test = TAG_PARAMS_TEST_COV
    if tag_biasparams_test is None:
        tag_biasparams_test = TAG_BIASPARAMS_TEST_COV
    if n_target is None:
        n_target = N_COVERAGE if idxs_subset is None else len(idxs_subset)
    tag_inf = build_tag_inf_conv(bx, n_cosmo, statistics, tag_masks)
    label = utils_plot.get_stat_label(statistics)
    base_info = {
        "label": label, "bx": bx, "n_cosmo": n_cosmo,
        "tag_inf": tag_inf, "path": None, "kind": None,
        "n_stored": 0, "n_cov": 0, "status": "missing", "message": "",
    }

    model_dir_path = dir_sbi / f"sbi{tag_inf}"
    if not model_dir_path.is_dir():
        base_info["message"] = f"no model directory: {model_dir_path.name}"
        return None, base_info

    # Prefer K=3 ensemble mix for the standard coverage test tag.
    use_ensemble = tag_test == build_tag_test_conv(statistics, tag_masks)
    if use_ensemble:
        samples_arr, param_names_all, kind = _load_ensemble_coverage_3d(
            statistics, tag_masks, bx_val=bx, n_cosmo_val=n_cosmo, k_members=k_members,
        )
        if samples_arr is None:
            base_info["message"] = str(kind)
            return None, base_info
        base_info["kind"] = kind
        base_info["path"] = f"ensemble×{N_ENSEMBLE_K}" if str(kind).startswith("ensemble") else str(kind)
        if param_names_all is None:
            base_info["status"] = "bad_model"
            base_info["message"] = "missing param_names.txt for ensemble coverage"
            return None, base_info
    else:
        fn, kind = _coverage_samples_path(tag_inf, tag_test)
        base_info["kind"] = kind
        if fn is None:
            base_info["message"] = (
                f"no coverage samples "
                f"(looked for samples_test…_pred.npy / _pred_inprogress.npy under {model_dir_path.name})"
            )
            return None, base_info
        base_info["path"] = str(fn)
        samples_arr = np.load(fn)
        fn_pn = model_dir_path / "param_names.txt"
        if not fn_pn.is_file():
            base_info["status"] = "bad_model"
            base_info["message"] = f"missing param_names.txt in {model_dir_path.name} (file={fn.name})"
            return None, base_info
        param_names_all = np.loadtxt(fn_pn, dtype=str)

    if samples_arr.ndim != 3:
        base_info["status"] = "bad_shape"
        base_info["message"] = (
            f"expected 3D samples (n_draw, n_obs, n_par), got shape={samples_arr.shape}"
        )
        return None, base_info

    n_stored = int(samples_arr.shape[1])
    base_info["n_stored"] = n_stored
    if n_stored == 0:
        base_info["status"] = "empty"
        base_info["message"] = "samples file has n_obs=0"
        return None, base_info

    theta_pred, covs_pred, param_names, rows = _moments_from_samples_3d(
        samples_arr, param_names_all, physical=True,
    )
    n_use = int(rows.size)
    base_info["n_cov"] = n_use
    n_nan_rows = n_stored - n_use

    if n_use == 0:
        base_info["status"] = "all_nan"
        base_info["message"] = (
            f"loaded ({kind}): shape={samples_arr.shape}, "
            f"but all {n_stored} stored obs are all-NaN / unusable"
        )
        return None, base_info

    kind_str = str(kind)
    is_incomplete = (
        "inprogress" in kind_str or n_stored < n_target or n_use < n_target
    )
    if is_incomplete:
        status = "incomplete"
        parts = [f"loaded ({kind})", f"shape={tuple(samples_arr.shape)}"]
        parts.append(f"usable={n_use}/{n_target} target")
        if n_stored != n_use:
            parts.append(f"stored={n_stored} ({n_nan_rows} all-NaN/failed rows dropped)")
        if "inprogress" in kind_str:
            parts.append("still inprogress — final _pred.npy not written yet")
        elif n_stored < n_target:
            parts.append(f"file truncated: only {n_stored} obs stored")
        base_info["status"] = status
        base_info["message"] = "; ".join(parts)
    else:
        base_info["status"] = "complete"
        base_info["message"] = (
            f"loaded ({kind}): usable={n_use}/{n_target}"
            + (f" (dropped {n_nan_rows} failed rows)" if n_nan_rows else "")
        )

    cosmo_vary, bias_vary, param_vary = utils_plot.load_training_params(
        TAG_PARAMS_TRAIN, TAG_BIASPARAMS_TRAIN, bx=bx,
    )
    theta_true_all = data_loader.load_theta_test(
        tag_params_test, tag_biasparams_test,
        cosmo_param_names_vary=cosmo_vary, bias_param_names_vary=bias_vary,
    )
    if theta_true_all.ndim == 1:
        theta_true_all = np.tile(theta_true_all, (samples_arr.shape[1], 1))
    elif idxs_subset is not None:
        theta_true_all = theta_true_all[idxs_subset]
    theta_true_all = theta_true_all[rows]

    fob_lists = {key: [] for key in FOB_KEYS}
    fom_marg_lists = {key: [] for key in FOB_KEYS}
    mse_lists = {key: [] for key in PARAMS_TRACK}
    delta_lists = {key: [] for key in PARAMS_TRACK}
    fob3_list = []
    fom_3d_list = []
    param_vary_list = list(param_vary)
    for i in range(n_use):
        fob, fob3 = compute_fob(theta_pred[i], covs_pred[i], param_names, theta_true_all[i], param_vary)
        fom_marg, fom_3d = compute_fom_key_block(
            covs_pred[i], param_names, theta_pred_row=theta_pred[i],
        )
        for key in FOB_KEYS:
            fob_lists[key].append(fob[key])
            fom_marg_lists[key].append(fom_marg[key])
        fob3_list.append(fob3)
        fom_3d_list.append(fom_3d)

        theta_pred_phys, names_phys = ui.unreparameterize_theta(theta_pred[i], param_names)
        names_phys = list(names_phys)
        for key, pname in PARAMS_TRACK.items():
            true_val = float(theta_true_all[i, param_vary_list.index(pname)])
            pred_val = float(theta_pred_phys[names_phys.index(pname)])
            err = pred_val - true_val
            mse_lists[key].append(err ** 2)
            delta_lists[key].append(err)

    row = {
        "bx": bx, "n_cosmo": n_cosmo, "n_sims": bx * n_cosmo,
        "n_cov": n_use, "n_stored": n_stored, "status": base_info["status"],
        "kind": kind,
    }
    for key in FOB_KEYS:
        row[f"fom_{key}"] = float(np.nanmean(fom_marg_lists[key]))
        row[f"fob_{key}"] = float(np.nanmean(fob_lists[key]))
    for key in PARAMS_TRACK:
        row[f"mse_{key}"] = float(np.nanmedian(mse_lists[key]))
        row[f"delta_{key}"] = float(np.nanmedian(delta_lists[key]))
    row["fom_3d"] = float(np.nanmean(fom_3d_list))
    row["fob3"] = float(np.nanmean(fob3_list))
    return row, base_info


def collect_coverage_grid(
    statistics, tag_masks, n_cosmo_values, bx_values, *, verbose=True,
    tag_test=None, tag_params_test=None, tag_biasparams_test=None, n_target=None,
    grid_label="Coverage", k_members=None,
):
    if tag_test is None:
        tag_test = build_tag_test_conv(statistics, tag_masks)
    label = utils_plot.get_stat_label(statistics)
    rows = []
    n_complete = n_incomplete = n_missing = 0
    if verbose:
        print(f"=== {grid_label} grid: {label} ===")
        print(f"tag_test = {tag_test}")
        print(f"grid: {len(bx_values)} bx × {len(n_cosmo_values)} n_cosmo = {len(bx_values) * len(n_cosmo_values)} points\n")

    for bx_val in bx_values:
        for n_cosmo in n_cosmo_values:
            m, info = load_coverage_metrics(
                bx_val, n_cosmo, statistics, tag_masks, tag_test=tag_test,
                tag_params_test=tag_params_test,
                tag_biasparams_test=tag_biasparams_test,
                n_target=n_target, k_members=k_members,
            )
            prefix = f"[{label}] bx={bx_val}, n_cosmo={n_cosmo}"
            if m is None:
                n_missing += 1
                if verbose:
                    print(f"MISSING  {prefix}: {info['message']}")
                continue
            rows.append(m)
            if info["status"] == "complete":
                n_complete += 1
                if verbose:
                    print(f"OK       {prefix}: {info['message']}")
            else:
                n_incomplete += 1
                if verbose:
                    print(f"INCOMPLETE {prefix}: {info['message']}")

    n_expected = len(bx_values) * len(n_cosmo_values)
    if verbose:
        print(
            f"\nSummary [{label}]: {len(rows)} loaded "
            f"({n_complete} complete, {n_incomplete} incomplete) / {n_expected} expected; "
            f"{n_missing} missing\n"
        )
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def n_cosmo_alpha(n_cosmo, n_cosmo_values=None, lo=NCOSMO_ALPHA_LO, hi=NCOSMO_ALPHA_HI):
    n_cosmo_values = sorted(n_cosmo_values if n_cosmo_values is not None else n_cosmo_arr)
    if len(n_cosmo_values) == 1:
        return hi
    t = n_cosmo_values.index(int(n_cosmo)) / (len(n_cosmo_values) - 1)
    return lo + t * (hi - lo)


def _draw_nsims_curves(ax, df, y_col, color, *, n_cosmo_values=None, y_scale=1.0):
    """Plot N_train curves (6-11 paper style: solid lines, no markers)."""
    n_cosmo_values = sorted(n_cosmo_values if n_cosmo_values is not None else df["n_cosmo"].unique())
    rgb = mcolors.to_rgb(color)
    for n_cosmo in n_cosmo_values:
        grp = df[df["n_cosmo"] == n_cosmo].sort_values("n_sims")
        if grp.empty or y_col not in grp.columns:
            continue
        rgba = (*rgb, n_cosmo_alpha(n_cosmo, n_cosmo_values))
        if len(grp) >= 1:
            ax.plot(
                grp["n_sims"], grp[y_col] / y_scale,
                color=rgba, ls="-", lw=1.5, zorder=1,
            )


def _n_cosmo_legend_handles(n_cosmo_values):
    handles, labels = [], []
    for n_cosmo in sorted(n_cosmo_values):
        alpha = n_cosmo_alpha(n_cosmo, n_cosmo_values)
        handles.append(plt.Line2D([0], [0], color=(0.5, 0.5, 0.5, alpha), ls="-", lw=1.5))
        labels.append(rf"$N_\mathrm{{cosmo}}={n_cosmo}$")
    return handles, labels


def _conv_legend_outside(fig, stat_handles=None, stat_labels=None, n_cosmo_values=None,
                         *, fontsize=11, bbox_to_anchor=(0.91, 0.5), right=0.90):
    handles, labels = [], []
    if stat_handles is not None:
        handles.extend(stat_handles)
        labels.extend(stat_labels)
    if n_cosmo_values is not None:
        h_nc, l_nc = _n_cosmo_legend_handles(n_cosmo_values)
        handles.extend(h_nc)
        labels.extend(l_nc)
    fig.legend(
        handles, labels, fontsize=fontsize, loc="center left",
        bbox_to_anchor=bbox_to_anchor, frameon=False, labelcolor="black",
    )
    fig.subplots_adjust(right=right)


def plot_conv_fom3d_fob3_nsims(
    df,
    color,
    *,
    n_cosmo_values=None,
    save_name=None,
):
    if df.empty:
        print("No data for convergence plot")
        return
    n_cosmo_values = sorted(n_cosmo_values if n_cosmo_values is not None else df["n_cosmo"].unique())
    ref3 = fob_chi2_sqrt_limit(3)
    fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
    _draw_nsims_curves(axes[0], df, "fom_3d", color, n_cosmo_values=n_cosmo_values)
    axes[0].set_ylabel(FOM3_YLABEL, fontsize=14)
    axes[0].set_yscale("log")
    axes[0].set_xscale("log")
    _draw_nsims_curves(
        axes[1], df, "fob3", color, n_cosmo_values=n_cosmo_values, y_scale=ref3,
    )
    h_ref = axes[1].axhline(1.0, color="gray", ls=":", lw=1, alpha=0.7, label=r"$1\sigma$")
    axes[1].set_ylabel(FOB3_YLABEL, fontsize=14)
    axes[1].set_xscale("log")
    axes[1].set_xlabel(XLABEL_NSIMS, fontsize=14)
    for ax in axes:
        ax.tick_params(which="both", labelsize=12)
    h_nc, l_nc = _n_cosmo_legend_handles(n_cosmo_values)
    axes[0].legend(h_nc, l_nc, fontsize=8.5, loc="best", frameon=False, labelcolor="black")
    axes[1].legend(handles=[h_ref], labels=[r"$1\sigma$"], fontsize=11, loc="best", frameon=False, labelcolor="black")
    fig.tight_layout()
    if save_name is not None:
        save_figure(fig, save_name)
    plt.show()


def plot_conv_all_combos_nsims(df_all, *, save_name=None):
    if df_all.empty:
        print("No data for convergence plot")
        return
    missing = [f"{p}_{k}" for k in FOB_KEYS for p in ("fom", "fob") if f"{p}_{k}" not in df_all.columns]
    if missing:
        raise KeyError(
            "df_all missing columns " + ", ".join(missing)
            + " (stale cache from sigma8_b1 era? rebuild with OVERWRITE_CACHE=True)"
        )
    full_labels = [utils_plot.get_stat_label(s) for s in STATISTICS_ARR_FID]
    short_labels = [get_stat_label_short(s) for s in STATISTICS_ARR_FID]
    n_cosmo_values = sorted(df_all["n_cosmo"].unique())
    gauss_ref = np.sqrt(2.0 / np.pi)
    lim1 = fob_chi2_sqrt_limit(1)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for ax, key in zip(axes[0], FOB_KEYS):
        for full_label, color in zip(full_labels, COLORS_FID):
            sub = df_all[df_all["stat_combo"] == full_label]
            _draw_nsims_curves(ax, sub, f"fom_{key}", color, n_cosmo_values=n_cosmo_values)
        ax.set_title(FOB_LABELS[key], fontsize=18, fontweight="bold", pad=8)
        ax.set_ylabel("FoM", fontsize=14)
        ax.set_yscale("log")
        ax.set_xscale("log")
    for ax, key in zip(axes[1], FOB_KEYS):
        for full_label, color in zip(full_labels, COLORS_FID):
            sub = df_all[df_all["stat_combo"] == full_label]
            _draw_nsims_curves(ax, sub, f"fob_{key}", color, n_cosmo_values=n_cosmo_values)
        ax.axhline(gauss_ref, color="k", ls="--", lw=1, alpha=0.7)
        ax.axhline(lim1, color="gray", ls=":", lw=1, alpha=0.7)
        ax.set_ylabel("FoB", fontsize=14)
        ax.set_xscale("log")
    fob_vals = []
    for key in FOB_KEYS:
        col = f"fob_{key}"
        if col in df_all.columns:
            fob_vals.extend(df_all[col].dropna().tolist())
    if fob_vals:
        ymin, ymax = float(np.nanmin(fob_vals)), float(np.nanmax(fob_vals))
        pad = 0.05 * (ymax - ymin) if ymax > ymin else 0.1
        fob_ylim = (max(0.0, ymin - pad), ymax + pad)
        for ax in axes[1]:
            ax.set_ylim(fob_ylim)
    for ax in axes[1]:
        ax.set_xlabel(XLABEL_NSIMS, fontsize=14)
    for ax in axes.ravel():
        ax.tick_params(labelsize=12)
    stat_handles = [
        plt.Line2D([0], [0], color=c, ls="-", lw=1.5)
        for c in COLORS_FID
    ]
    fig.tight_layout()
    _conv_legend_outside(
        fig, stat_handles=stat_handles, stat_labels=short_labels,
        n_cosmo_values=n_cosmo_values,
        fontsize=13, bbox_to_anchor=(0.91, 0.5), right=0.90,
    )
    if save_name is not None:
        save_figure(fig, save_name)
    plt.show()


# --- Fig 5 PP helpers ---

def _param_latex_body(pn):
    s = utils_plot.param_label_dict[pn]
    return s[1:-1] if s.startswith("$") and s.endswith("$") else s


def _physical_from_rp(arr):
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0]
    out[..., 1] = arr[..., 1]
    out[..., 2] = arr[..., 2] / arr[..., 1]
    return out


def _ranks(samples_do, truth_o):
    return np.mean(samples_do < truth_o[np.newaxis, :], axis=0)


def _emp_coverage(ranks, cred_levels):
    a_min = 2.0 * np.abs(ranks[np.isfinite(ranks)] - 0.5)
    a_min.sort()
    return np.searchsorted(a_min, cred_levels, side="right") / a_min.size


def _gaussian_pp_miscal(cred, k):
    """PP curve if truth is Gaussian but reported σ = k × true σ."""
    from scipy.special import erfinv, erf
    cred = np.asarray(cred, dtype=float)
    return erf(float(k) * erfinv(cred))


def _gaussian_ref_pairs(sigma_scale_refs):
    """Group k-factors into (k_lo, k_hi) pairs for legend/styling."""
    refs = list(sigma_scale_refs)
    if not refs:
        return []
    if isinstance(refs[0], (tuple, list)) and len(refs[0]) == 2:
        pairs = [(float(a), float(b)) for a, b in refs]
    else:
        ks = sorted(float(k) for k in refs)
        los = [k for k in ks if k < 1.0]
        his = [k for k in ks if k > 1.0]
        his_desc = list(reversed(his))
        n = min(len(los), len(his_desc))
        pairs = list(zip(los[:n], his_desc[:n]))
        extras = los[n:] + his_desc[n:] + [k for k in ks if k == 1.0]
        for k in extras:
            pairs.append((k, k))
    pairs.sort(key=lambda p: max(abs(np.log(p[0])), abs(np.log(p[1]))))
    return pairs


def _load_key_samples_ensemble(statistics, mask, names_need_rp):
    """K=3 coverage mixture; materialize only needed columns."""
    samples, names = _load_ensemble_coverage_for_combo(statistics, mask)
    names = list(names)
    idxs = [names.index(pn) for pn in names_need_rp]
    return np.asarray(samples[:, :, idxs], dtype=np.float64)


def _add_pp_split_legends(ax, stat_labels):
    """Stats upper-left; Gaussian miscalibration refs lower-right (first panel only)."""
    stat_set = set(stat_labels)
    h_all, l_all = ax.get_legend_handles_labels()
    h_stat, l_stat, h_gauss, l_gauss = [], [], [], []
    for h, lab in zip(h_all, l_all):
        if not lab:
            continue
        if lab.startswith("Gaussian"):
            h_gauss.append(h)
            l_gauss.append(lab)
        elif lab in stat_set:
            h_stat.append(h)
            l_stat.append(lab)
    leg_stat = ax.legend(
        h_stat, l_stat, loc="upper left", fontsize=10,
        frameon=False, labelcolor="black",
    )
    ax.add_artist(leg_stat)
    ax.legend(
        h_gauss, l_gauss, loc="lower right", fontsize=8,
        frameon=False, labelcolor="black",
    )


def _plot_pp_overlay(
    pp_emp, save_name, *, param_names_plot, colors, labels, cred_levels,
    title_suffix=None, sigma_scale_refs=PP_GAUSSIAN_SIGMA_REFS,
):
    n_r = pp_emp.shape[0]
    n_cols = len(param_names_plot)
    fig, axes = plt.subplots(
        1, n_cols, figsize=(4.6 * n_cols, 3.3),
        gridspec_kw={"wspace": 0.05},
    )
    axes = np.atleast_1d(axes)
    pairs = _gaussian_ref_pairs(sigma_scale_refs) if sigma_scale_refs is not None else []
    if pairs:
        # Wider grey span so nearby miscalibration refs read more distinctly.
        greys = np.linspace(0.05, 0.72, len(pairs))
    for c in range(n_cols):
        ax = axes[c]
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.7, zorder=1)
        for i_p, (k_lo, k_hi) in enumerate(pairs):
            grey = str(greys[i_p])
            lab = None
            if c == 0:
                if np.isclose(k_lo, k_hi):
                    lab = rf"Gaussian ${k_lo:g}\sigma$"
                else:
                    lab = rf"Gaussian ${k_lo:g}\sigma/{k_hi:g}\sigma$"
            for k in dict.fromkeys((k_lo, k_hi)):
                ax.plot(
                    cred_levels, _gaussian_pp_miscal(cred_levels, k),
                    color=grey, lw=1.15, ls=":",
                    label=lab,
                    zorder=1.5,
                )
                lab = None
        for r in range(n_r):
            ax.plot(
                cred_levels, pp_emp[r, c],
                color=colors[r], lw=1.5,
                label=labels[r] if c == 0 else None,
                zorder=2,
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ticks = np.arange(0, 1.01, 0.2)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("credibility level", fontsize=12)
        ax.set_ylabel("empirical coverage", fontsize=12, labelpad=2.5)
        if c == 0:
            _add_pp_split_legends(ax, labels)
        title = rf"{utils_plot.param_label_dict[param_names_plot[c]]}"
        if title_suffix:
            title = rf"{title} {title_suffix}"
        ax.set_title(title, fontsize=15, fontweight="bold")
    plt.tight_layout(w_pad=1.0)
    save_figure(fig, save_name)
    plt.show()


def _coverage_keep_lists():
    """Shared fig4/fig5 filtering — require K=3 coverage ensemble files per combo."""
    tags_inf, labels, colors, tags_test, _keep_top, cosmo_vary, bias_vary, param_vary = (
        setup_coverage_test()
    )
    keep = []
    for statistics, mask in zip(STATISTICS_ARR_FID, TAGS_MASK_FID):
        keep.append(ensemble_coverage_members_exist(statistics, mask))
    tags_test_ok = [tags_test[i] for i, k in enumerate(keep) if k]
    tags_inf_ok = [tags_inf[i] for i, k in enumerate(keep) if k]
    colors_ok = [colors[i] for i, k in enumerate(keep) if k]
    stats_ok = [STATISTICS_ARR_FID[i] for i, k in enumerate(keep) if k]
    masks_ok = [TAGS_MASK_FID[i] for i, k in enumerate(keep) if k]
    labels_abbrev = [get_stat_label_short(s) for s in stats_ok]
    print(f"coverage ensemble keep (K={N_ENSEMBLE_K}):", keep)
    return {
        "tags_inf": tags_inf,
        "labels": labels,
        "colors": colors,
        "tags_test": tags_test,
        "keep": keep,
        "cosmo_vary": cosmo_vary,
        "bias_vary": bias_vary,
        "param_vary": param_vary,
        "tags_test_ok": tags_test_ok,
        "tags_inf_ok": tags_inf_ok,
        "colors_ok": colors_ok,
        "stats_ok": stats_ok,
        "masks_ok": masks_ok,
        "labels_abbrev": labels_abbrev,
    }


def _load_ensemble_coverage_for_combo(statistics, mask):
    """K=3 concatenated coverage samples + param names (allows inprogress)."""
    samples, missing = load_ensemble_member_samples(
        statistics, mask, test_mode="coverage", k_members=N_ENSEMBLE_K,
        allow_inprogress=True,
    )
    if samples is None:
        raise FileNotFoundError(
            f"ensemble coverage missing for {get_stat_label_short(statistics)}: "
            + "; ".join(missing)
        )
    fn_pn = model_dir(statistics, mask, 0) / "param_names.txt"
    names = list(np.loadtxt(fn_pn, dtype=str))
    n_use = int(np.any(np.isfinite(samples), axis=(0, 2)).sum()) if samples.ndim == 3 else 0
    n_obs = int(samples.shape[1]) if samples.ndim == 3 else 0
    if n_use < n_obs:
        print(
            f"  {get_stat_label_short(statistics)}: using {n_use}/{n_obs} finite "
            f"coverage obs (inprogress / partial OK)"
        )
    return samples, names


# =============================================================================
# Fig 2 — Statistics: training-set ranges
# =============================================================================

def complete_train_cosmologies(statistic):
    """Training cosmology indices with all bx bias files present for this statistic."""
    d = data_loader.get_dir_statistics(
        statistic, TAG_PARAMS_TRAIN, TAG_BIASPARAMS_TRAIN, tag_noise=TAG_NOISE_TRAIN,
    )
    pat = re.compile(rf"{statistic}_(\d+)_b\d+\.npy$")
    counts = Counter(int(m.group(1)) for fn in os.listdir(d) if (m := pat.match(fn)))
    return np.sort([i for i, c in counts.items() if c >= bx])


def plot_fig2_statistics_ranges(save_name="fig2_statistics_ranges"):
    def _build_fig2_arrays():
        """Load training bands + SHAMe overlays (slow I/O); cache the plot arrays."""
        shame_stats = {}
        for tag_mock in NBAR_TAGS_STATS:
            k_pk_s, y_pk_s, _ = data_loader.load_data_shame("pk", tag_mock)
            k_pgm_s, y_pgm_s, _ = data_loader.load_data_shame("pgm", tag_mock)
            _, y_b_s, _ = data_loader.load_data_shame("bispec", tag_mock)
            shame_stats[tag_mock] = {
                "pk": (np.asarray(k_pk_s), np.asarray(y_pk_s)),
                "pgm": (np.asarray(k_pgm_s), np.asarray(y_pgm_s)),
                "bispec": (np.arange(len(y_b_s)), np.asarray(y_b_s)),
            }
        train = {}
        for statistic in ("pk", "pgm", "bispec"):
            idxs = complete[statistic]
            rng = np.random.default_rng(seed=42)
            sub = np.sort(rng.choice(idxs, size=min(n_cosmo_max_stats, len(idxs)), replace=False))
            k, ys, _, _ = data_loader.load_data_muchisimocks(
                statistic, TAG_PARAMS_TRAIN, TAG_BIASPARAMS_TRAIN,
                tag_noise=TAG_NOISE_TRAIN, bx=bx, cosmo_indices=sub,
            )
            median, p1, p16, p84, p99 = stats_summary(ys)
            x = np.arange(len(median)) if statistic == "bispec" else np.asarray(k)
            train[statistic] = dict(
                x=x, median=median, p1=p1, p16=p16, p84=p84, p99=p99,
            )
        return {"train": train, "shame": shame_stats}

    # Subsample only cosmologies with all bx bias files (training stats may still be running).
    complete = {s: complete_train_cosmologies(s) for s in ("pk", "pgm", "bispec")}
    n_cosmo_train = int(TAG_PARAMS_TRAIN.split("_n")[-1])
    partial = {s: len(v) for s, v in complete.items() if len(v) < n_cosmo_train}
    cache_name = (
        f"fig2_stat_ranges_{TAG_PARAMS_TRAIN}{TAG_BIASPARAMS_TRAIN}"
        f"{TAG_NOISE_TRAIN}_bx{bx}_n{n_cosmo_max_stats}"
    )
    if partial:
        print(f"Training stats incomplete (complete cosmologies: {partial} of {n_cosmo_train}); not caching")
        arrays = _build_fig2_arrays()
    else:
        arrays = load_or_build(cache_name, _build_fig2_arrays)
    train, shame_stats = arrays["train"], arrays["shame"]

    def plot_shame_nbars(ax, statistic, *, with_labels=False):
        for tag_mock in NBAR_TAGS_STATS:
            x, y = shame_stats[tag_mock][statistic]
            ax.plot(
                x, y,
                color=NBAR_COLORS_STATS[tag_mock],
                linestyle=SHAME_LINESTYLE,
                linewidth=SHAME_LINEWIDTH,
                label=NBAR_LABELS_STATS[tag_mock] if with_labels else None,
                zorder=5 if tag_mock == TAG_MOCK_SHAME else 4,
            )

    def add_split_legends(ax):
        """Training percentiles upper-right; SHAMe n̄ lower-left (left panel only)."""
        h_all, l_all = ax.get_legend_handles_labels()
        train_keys = {"training set median", "16–84%", "1–99%"}
        h_train, l_train, h_shame, l_shame = [], [], [], []
        for h, lab in zip(h_all, l_all):
            if lab in train_keys:
                h_train.append(h)
                l_train.append(lab)
            else:
                h_shame.append(h)
                l_shame.append(lab)
        leg_train = ax.legend(
            h_train, l_train, loc="upper right", fontsize=LEGENDSIZE,
            frameon=False, labelcolor="black",
        )
        ax.add_artist(leg_train)
        ax.legend(
            h_shame, l_shame, loc="lower left",
            fontsize=LEGENDSIZE - 1,
            title="SHAMe high-fidelity mock",
            title_fontsize=LEGENDSIZE - 1,
            frameon=False, labelcolor="black",
        )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # P(k) — legends only on this panel
    t = train["pk"]
    plot_stat_band(
        axes[0], t["x"], t["median"], t["p1"], t["p16"], t["p84"], t["p99"],
        COLOR_STAT["pk"], with_labels=True,
    )
    plot_shame_nbars(axes[0], "pk", with_labels=True)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel(r"$k\,[h/\mathrm{Mpc}]$", fontsize=LABELSIZE)
    axes[0].set_ylabel(r"$P(k)\;[h^{-3}\,\mathrm{Mpc}^{3}]$", fontsize=LABELSIZE)
    add_split_legends(axes[0])

    # P_gm(k)
    t = train["pgm"]
    plot_stat_band(
        axes[1], t["x"], t["median"], t["p1"], t["p16"], t["p84"], t["p99"],
        COLOR_STAT["pgm"], with_labels=False,
    )
    plot_shame_nbars(axes[1], "pgm", with_labels=False)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel(r"$k\,[h/\mathrm{Mpc}]$", fontsize=LABELSIZE)
    axes[1].set_ylabel(r"$P_{gm}(k)\;[h^{-3}\,\mathrm{Mpc}^{3}]$", fontsize=LABELSIZE)

    # Bispectrum (triangle bin index; matches 2026-03-10_load_statistics)
    t = train["bispec"]
    plot_stat_band(
        axes[2], t["x"], t["median"], t["p1"], t["p16"], t["p84"], t["p99"],
        COLOR_STAT["bispec"], with_labels=False,
    )
    plot_shame_nbars(axes[2], "bispec", with_labels=False)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("triangle bin index", fontsize=LABELSIZE)
    axes[2].set_ylabel(r"$k_1k_2k_3\,B(k_1,k_2,k_3)\;[h^{-3}\,\mathrm{Mpc}^{3}]$", fontsize=LABELSIZE)

    for ax in axes:
        ax.tick_params(labelsize=TICKSIZE)

    plt.tight_layout()
    save_figure(fig, save_name)
    plt.show()


# =============================================================================
# Fig 3 — Cosmic variance contours
# =============================================================================

def plot_fig3_cosmic_variance_contours(save_name="fig3_cosmic_variance_contours", *, param_names=None):
    """CV-mean posteriors of every statistic combination; param_names default PARAM_NAMES_CONTOURS_BL."""
    param_names = list(param_names or PARAM_NAMES_CONTOURS_BL)
    tags_inf, labels, colors, tags_test, keep, theta_full, _, param_vary = setup_fixed_mean_test()
    print("keep (top-model samples on disk):", keep)
    print("ensemble keep (cvmean):", ensemble_samples_exist(test_mode="cvmean"))
    plot_fiducial_ensemble_contours(
        test_mode="cvmean",
        theta_show=np.array([theta_full[param_vary.index(pn)] for pn in param_names]),
        extents=_contour_extents(param_names, extents_contours),
        param_names=param_names,
        unreparameterize=True,
        save_name=save_name,
        title=None,
        **_contour_legend_kw(param_names),
    )


def _contour_legend_kw(param_names):
    """Legend placement for the fiducial contour figures: the 3-parameter layout (slightly above LOC_LEGEND), or
    the top-right empty panel for more parameters (as Fig 7 with b2, bs2)."""
    if len(param_names) <= len(PARAM_NAMES_ZOOM):
        return dict(loc_legend=(LOC_LEGEND[0], LOC_LEGEND[1] + 0.08), fontsize_legend=FONTSIZE_LEGEND_FID_CONTOURS)
    return dict(legend_location=(0, 2), legend_loc="upper left", loc_legend=(0.0, 1.0),
                fontsize_legend=FONTSIZE_LEGEND_FID_CONTOURS)


# =============================================================================
# Fig 4 — Coverage prediction bias
# =============================================================================

def plot_fig4_coverage_binned_diff(save_name="fig4_coverage_binned_diff"):
    param_names_plot = param_names_key
    cov = _coverage_keep_lists()
    colors_ok = cov["colors_ok"]
    stats_ok = cov["stats_ok"]
    masks_ok = cov["masks_ok"]
    labels_abbrev = cov["labels_abbrev"]
    cosmo_vary = cov["cosmo_vary"]
    bias_vary = cov["bias_vary"]
    param_vary = cov["param_vary"]
    if not stats_ok:
        print(f"Fig 4: no statistic combo has all {N_ENSEMBLE_K} coverage members yet; skipping")
        return None

    def _build_fig4_coverage_arrays():
        names_show = list(param_names_key_rp)
        theta_pred_list, theta_true_list, covs_list = [], [], []
        names_u = None
        for statistics, mask in zip(stats_ok, masks_ok):
            samples_arr, param_names = _load_ensemble_coverage_for_combo(statistics, mask)
            param_names = list(param_names)
            i_show = [param_names.index(pn) for pn in names_show]
            samples_show = samples_arr[:, :, i_show]
            theta_pred, covs_pred, names_u, rows = _moments_from_samples_3d(
                samples_show, names_show, physical=True,
            )
            theta_true_all = data_loader.load_theta_test(
                TAG_PARAMS_TEST_COV, TAG_BIASPARAMS_TEST_COV,
                cosmo_param_names_vary=cosmo_vary, bias_param_names_vary=bias_vary,
            )
            if theta_true_all.ndim == 1:
                theta_true_all = np.tile(theta_true_all, (samples_arr.shape[1], 1))
            theta_true_phys = theta_true_all[rows]
            tt = np.column_stack(
                [theta_true_phys[:, list(param_vary).index(pn)] for pn in names_u]
            )
            theta_pred_list.append(theta_pred)
            theta_true_list.append(tt)
            covs_list.append(covs_pred)
        return {
            "theta_pred_u": theta_pred_list,
            "theta_true_u": theta_true_list,
            "covs_u": covs_list,
            "names_u": list(names_u),
        }

    _fig4 = load_or_build("fig4_coverage_arrays_fid" + eku.ensemble_cache_tag() + "_ip", _build_fig4_coverage_arrays)
    theta_pred_u = _fig4["theta_pred_u"]
    theta_true_u = _fig4["theta_true_u"]
    names_u = _fig4["names_u"]

    idxs_plot = [names_u.index(pn) for pn in param_names_plot]
    n_rows, n_cols = len(stats_ok), len(param_names_plot)

    fig, axes = plt.subplots(
        1, n_cols, figsize=(4.6 * n_cols, 3.3),
        gridspec_kw={"wspace": 0.35},
    )
    axes = np.atleast_1d(axes)

    for c, pp in enumerate(idxs_plot):
        ax = axes[c]
        body = _param_latex_body(param_names_plot[c])

        true_all = np.concatenate([theta_true_u[r][:, pp] for r in range(n_rows)])
        true_all = true_all[np.isfinite(true_all)]
        edges = np.linspace(np.min(true_all), np.max(true_all), n_bins_fig4 + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])

        half = 0.0
        ax.axhline(0.0, color="k", ls="--", lw=1.2, alpha=0.7, zorder=1)
        for r in range(n_rows):
            true_vals = theta_true_u[r][:, pp]
            y_vals = theta_pred_u[r][:, pp] - true_vals
            ok = np.isfinite(true_vals) & np.isfinite(y_vals)
            x, y = true_vals[ok], y_vals[ok]
            medians = np.full(n_bins_fig4, np.nan)
            p16s = np.full(n_bins_fig4, np.nan)
            p84s = np.full(n_bins_fig4, np.nan)
            for i in range(n_bins_fig4):
                m = (x >= edges[i]) & (x < edges[i + 1] if i < n_bins_fig4 - 1 else x <= edges[i + 1])
                if np.count_nonzero(m) == 0:
                    continue
                p16, med, p84 = np.percentile(y[m], [16, 50, 84])
                medians[i], p16s[i], p84s[i] = med, p16, p84
            finite = np.isfinite(medians)
            if np.any(finite):
                half = max(
                    half,
                    float(np.nanmax(np.abs(p16s[finite]))),
                    float(np.nanmax(np.abs(p84s[finite]))),
                )
                ax.fill_between(
                    centers[finite], p16s[finite], p84s[finite],
                    color=colors_ok[r], alpha=0.22, linewidth=0, zorder=2,
                )
                ax.plot(
                    centers[finite], medians[finite],
                    color=colors_ok[r], lw=1.5,
                    label=labels_abbrev[r] if c == 0 else None,
                    zorder=3,
                )

        ax.set_ylim(-1.05 * max(half, 1e-12), 1.05 * max(half, 1e-12))
        ax.set_xlabel(rf"${body}^{{\mathrm{{true}}}}$", fontsize=14)
        ax.set_ylabel(
            rf"${body}^{{\mathrm{{pred}}}} - {body}^{{\mathrm{{true}}}}$",
            fontsize=14, labelpad=1.5,
        )
        if c == 0:
            ax.legend(
                fontsize=11, loc="lower left", bbox_to_anchor=(0.0, -0.04),
                frameon=False, labelcolor="black",
            )

    plt.tight_layout(w_pad=3.0)
    save_figure(fig, save_name)
    plt.show()


# =============================================================================
# Fig 5 — Coverage PP plots
# =============================================================================


def plot_fig5_coverage_pp_center(save_name=None, n_center_pts=None):
    if n_center_pts is None:
        n_center_pts = n_center
    if save_name is None:
        save_name = f"fig5_coverage_pp_center{n_center_pts}"

    param_names_plot = list(param_names_key)
    cov = _coverage_keep_lists()
    colors_ok = cov["colors_ok"]
    stats_ok = cov["stats_ok"]
    masks_ok = cov["masks_ok"]
    labels_abbrev = cov["labels_abbrev"]
    cosmo_vary = cov["cosmo_vary"]
    bias_vary = cov["bias_vary"]
    param_vary = cov["param_vary"]
    if not stats_ok:
        print(f"Fig 5: no statistic combo has all {N_ENSEMBLE_K} coverage members yet; skipping")
        return None
    n_rows = len(stats_ok)
    n_cols = len(param_names_plot)
    cred_levels = np.linspace(0.0, 1.0, 51)

    theta_test_all = data_loader.load_theta_test(
        TAG_PARAMS_TEST_COV,
        TAG_BIASPARAMS_TEST_COV,
        cosmo_param_names_vary=cosmo_vary,
        bias_param_names_vary=bias_vary,
    )
    if tag_reparam:
        theta_test_all, names_theta = utils_inference.reparameterize_theta(
            theta_test_all, list(param_vary),
        )
    else:
        names_theta = list(param_vary)
    names_theta = list(names_theta)
    names_need_rp = ["omega_cold", "sigma8_cold", "sigma8_cold_x_b1"]
    i_t = [names_theta.index(pn) for pn in names_need_rp]
    theta_phys_all = _physical_from_rp(theta_test_all[:, i_t])

    _bounds_key = [extents[pn] for pn in param_names_plot]
    _center = np.array([0.5 * (lo + hi) for lo, hi in _bounds_key])
    _scale = np.array([0.5 * (hi - lo) for lo, hi in _bounds_key])
    _dist3d = np.sqrt(np.sum(((theta_phys_all - _center) / _scale) ** 2, axis=1))
    idxs_c = np.argsort(_dist3d)[:n_center_pts]
    mask_center = np.zeros(theta_phys_all.shape[0], dtype=bool)
    mask_center[idxs_c] = True
    print(
        f"Center-{n_center_pts}: prior midpoints {_center}, "
        f"max normalized 3D dist = {_dist3d[idxs_c].max():.3f}"
    )

    def _build_fig5_pp_emp_center():
        pp = np.full((n_rows, n_cols, cred_levels.size), np.nan)
        for r in range(n_rows):
            samples_rp = _load_key_samples_ensemble(stats_ok[r], masks_ok[r], names_need_rp)
            ok = np.all(np.isfinite(samples_rp.mean(axis=0)), axis=1) & mask_center
            print(f"  {labels_abbrev[r]}: {np.count_nonzero(ok)}/{n_center_pts} center points usable")
            samples_phys = _physical_from_rp(samples_rp[:, ok, :])
            theta_phys = theta_phys_all[ok]
            for c in range(n_cols):
                ranks = _ranks(samples_phys[:, :, c], theta_phys[:, c])
                pp[r, c] = _emp_coverage(ranks, cred_levels)
        return pp

    pp_emp_center = load_or_build(
        "fig5_pp_emp_arr_fid" + eku.ensemble_cache_tag() + f"_ip_center{n_center_pts}", _build_fig5_pp_emp_center,
    )
    _plot_pp_overlay(
        pp_emp_center, save_name,
        param_names_plot=param_names_plot,
        colors=colors_ok, labels=labels_abbrev, cred_levels=cred_levels,
    )


# =============================================================================
# Fig 6 — SHAMe OOD contours
# =============================================================================

def plot_fig6_shame_contours(save_name="fig6_shame_contours", *, param_names=None):
    """SHAMe posteriors of every statistic combination; param_names default PARAM_NAMES_CONTOURS_BL.
    No truth marker for b_lap (bl): the SHAMe value is only a fit (as Figs 7 and B2)."""
    param_names = list(param_names or PARAM_NAMES_CONTOURS_BL)
    tags_inf, labels, colors, tags_test, keep, param_vary, _ = setup_shame_test()
    print("keep (top-model samples on disk):", keep)
    print("ensemble keep (shame):", ensemble_samples_exist(test_mode="shame", tag_mock=TAG_MOCK_SHAME))
    theta_dict = data_loader.load_params_ood(DATA_MODE_TEST_SHAME, TAG_MOCK_SHAME)
    plot_fiducial_ensemble_contours(
        test_mode="shame",
        tag_mock=TAG_MOCK_SHAME,
        theta_show=np.array([np.nan if pn == "bl" else theta_dict.get(pn, np.nan) for pn in param_names]),
        extents=_contour_extents(param_names, extents_contours),
        param_names=param_names,
        save_name=save_name,
        title=None,
        **_contour_legend_kw(param_names),
    )


# =============================================================================
# Fig 7 — Training noise and number density
# =============================================================================

def _kmax_label_overall(tag_mask):
    """'_kp0.15_kpgm0.15_kb0.15' -> 'k_max = 0.15'; mixed cuts listed per statistic."""
    ks = re.findall(r"_k(p|pgm|b)(\d\.\d\d)", tag_mask)
    vals = sorted({v for _, v in ks})
    if len(vals) == 1:
        return rf"$k_\mathrm{{max}}={vals[0]}$"
    names = {"p": "P", "pgm": "P_{gm}", "b": "B"}
    return ", ".join(rf"$k_{{{names[s]}}}={v}$" for s, v in ks)


def plot_fig7_noise_impact_contours_nbars(save_name="fig7_noise_impact_contours_nbars", *, k_members=None,
                                          all_params=False, param_names=None, statistics=None,
                                          extents=None, masks_by_nbar=None):
    """SHAMe × 3 n̄ (filled) + phase-matched mock (mean of 10 noise realizations) × 3 n̄ (unfilled, orange
    shades matched by n̄); K-member ensemble mixtures (default N_ENSEMBLE_K; k_members=1 = top model only).
    Matched and SHAMe share ICs and the bias/noise truth.
    all_params=True: every varied cosmological and bias parameter (no noise amplitudes) instead of
    (Ω_c, σ8, b1); no truth marker for b_lap (as figB).
    param_names: explicit list of parameters to plot (overrides all_params), e.g. adding b2 / bs2.
    statistics: statistic combo at its fiducial cuts (default P + P_gm + B, the paper figure); titled when given,
    SHAMe contours in that combo's paper color.
    extents: {param: [lo, hi]} overriding the default axis ranges (full prior for Ω_c / σ8, b1 zoomed to [0.3, 0.6]).
    masks_by_nbar: {tag_mock: tag_mask} to use a different scale cut per density (same cut for SHAMe and matched);
    densities not listed use the fiducial cut. Labels then carry the cut."""
    if k_members is None:
        k_members = N_ENSEMBLE_K
    statistics_full = list(statistics or STATISTICS_FULL_ROW)
    tag_mask_full = fiducial_mask_for_statistics(statistics_full)
    nbar_tags = NBAR_TAGS_SCALE
    # SHAMe in the combo's paper color (COLOR_NOISY for the full combo); phase-matched always orange
    shades_noisy = _nbar_shades(COLORS_FID[STATISTICS_ARR_FID.index(statistics_full)])
    shades_matched = _nbar_shades(COLOR_MATCHED)
    fn_pn = model_dir(statistics_full, tag_mask_full, 0) / "param_names.txt"
    names = list(np.loadtxt(fn_pn, dtype=str))

    samples_list, colors_b, labels_b, shades_b = [], [], [], []
    linestyles_b, linewidths_b = [], []
    missing_b, existing_b = [], []
    # Dummy tags for plot_contours_inf labeling (samples_list path).
    tags_inf_b, tags_test_b = [], []

    for test_mode, shades, filled, lab_mock in (
        ("shame", shades_noisy, True, "SHAMe"),
        ("matchedmean", shades_matched, False, "phase-matched"),
    ):
        for i, tag_mock in enumerate(nbar_tags):
            tag_mask_nbar = (masks_by_nbar or {}).get(tag_mock, tag_mask_full)
            label = f"{lab_mock}, {NBAR_LABELS[tag_mock]}"
            if masks_by_nbar:
                label += " (fiducial cut)" if tag_mask_nbar == tag_mask_full else f" ({_kmax_label_overall(tag_mask_nbar)})"
            samples, missing = load_ensemble_member_samples(
                statistics_full, tag_mask_nbar,
                test_mode=test_mode, tag_mock=tag_mock, k_members=k_members,
                n_total=CONTOUR_N_DRAWS,
            )
            if samples is None:
                missing_b.append((label, "; ".join(missing)))
                continue
            existing_b.append(label)
            arr = samples if samples.ndim == 2 else samples[:, 0, :]
            samples_list.append((arr, names))
            colors_b.append(shades[i])
            labels_b.append(label)
            shades_b.append(filled)
            linestyles_b.append("-")
            linewidths_b.append(1.0 if filled else 1.5)
            tags_inf_b.append(eku.ensemble_cache_tag(k_members) + f"_{test_mode}_{tag_mock}{tag_mask_nbar}")
            tags_test_b.append("")

    if missing_b:
        print("Missing fig 7 sample files:")
        for label, fn in missing_b:
            print(f"  - {label}: {fn}")
    print(f"Found {len(existing_b)}/{len(existing_b) + len(missing_b)} (K={k_members} ensemble).")
    if not samples_list:
        print("Fig 7: no SHAMe or phase-matched ensemble samples yet; skipping")
        return None

    cosmo_vary, bias_vary, param_vary = utils_plot.load_training_params(
        TAG_PARAMS_TRAIN, TAG_BIASPARAMS_TRAIN, bx=bx,
    )
    _cosmo_bias = set(genp.get_bounds("cosmo")) | set(genp.get_bounds("bias"))
    # all_params: the inferred cosmological + bias parameters (names in the model, or inside a reparameterized name)
    if param_names is not None:
        param_names_plot = list(param_names)
    elif all_params:
        param_names_plot = [pn for pn in param_vary if pn in _cosmo_bias and any(n == pn or n.endswith("_x_" + pn) for n in names)]
    else:
        param_names_plot = list(PARAM_NAMES_ZOOM)
    big = len(param_names_plot) > len(PARAM_NAMES_ZOOM)   # more than the paper's 3: bigger corner, legend top right
    truth_locs, truth_cols = [], []
    for i, tag_mock in enumerate(nbar_tags):
        theta_ood = data_loader.load_theta_ood(
            DATA_MODE_TEST_SHAME, tag_mock,
            cosmo_param_names_vary=cosmo_vary,
            bias_param_names_vary=bias_vary,
        )
        theta_vec = theta_ood[idx_obs] if np.ndim(theta_ood) == 2 else theta_ood
        truth_locs.append({pn: float(theta_vec[param_vary.index(pn)]) for pn in param_names_plot
                           if pn != "bl" and np.isfinite(theta_vec[param_vary.index(pn)])})
        truth_cols.append(shades_noisy[i])

    extents_b_nbar = extents_contours.copy()
    extents_b_nbar["b1"] = [0.25, 0.60]   # the n̄ = 5.4e-4 posteriors reach below 0.3 (clipped there before)
    if big:   # zoom on the key parameters; the other bias parameters use the samples' range
        extents_b_nbar = {pn: extents_b_nbar[pn] for pn in PARAM_NAMES_ZOOM}
    extents_b_nbar.update(extents or {})

    fig = plotter.plot_contours_inf(
        param_names=param_names_plot, idx_obs=idx_obs, theta_obs_true=None,
        inf_methods=["sbi"] * len(samples_list),
        tags_inf=tags_inf_b, tags_test=tags_test_b,
        colors=colors_b, labels=labels_b, shades=shades_b,
        linestyles=linestyles_b,
        linewidths=linewidths_b,
        title=get_stat_label_short(statistics_full) if statistics else None,
        extents=extents_b_nbar,
        figsize=(1.5 * len(param_names_plot),) * 2 if big else FIGSIZE_CORNER, unreparameterize=True,
        fontsize_legend=12 if big else 8,
        legend_location=(0, 2) if big else (0, 1),
        legend_loc="upper left",
        loc_legend=(0.0, 1.0) if big else (0.12, 1.12),   # 6 entries: clear the σ8 panel (zoom)
        **_contour_smoothing(len(samples_list)),
        samples_list=samples_list,
        add_truth=True,
        truth_locations=truth_locs,
        truth_colors=truth_cols,
        show=False,
    )
    if fig is not None:
        save_figure(fig, save_name)
    plt.show()


# =============================================================================
# Fig 8 — Scale dependence FoB (P_gg fixed at KMAX_PK)
# =============================================================================

def plot_fig8_scale_dependence_fob3_nbars(
    *,
    nbar_tags=None,
    save_name="fig8_scale_dependence_fob3_nbars",
    report_missing=True,
    param_names_fob=None,
    fob_keys=None,
    ylabel=None,
):
    """Fig8 scale FoB3 with multiple SHAMe number densities as color shades."""
    if nbar_tags is None:
        nbar_tags = NBAR_TAGS_SCALE
    ref3 = fob_chi2_sqrt_limit(3)
    load_shame_fob3._param_names_fob = param_names_fob
    load_shame_fob3._fob_keys = fob_keys
    # two panels (B on x, P_gm on x); the joint k_B = k_Pgm panel was dropped (user, 2026-11-24)
    fig, axes = plt.subplots(2, 1, figsize=(7, 6.6), sharey=True)
    nbar_legend_shades = _nbar_shades("0.25")

    panel_specs = [
        (
            axes[0],
            _sweep_bispec_fob3,
            r"$k_\mathrm{max}^{B_\mathrm{ggg}}\,[h/\mathrm{Mpc}]$",
            True,
        ),
        (
            axes[1],
            _sweep_pgm_fob3,
            r"$k_\mathrm{max}^{P_\mathrm{gm}}\,[h/\mathrm{Mpc}]$",
            False,
        ),
    ]

    for ax, sweep_fn, xlabel, bispec_sweep in panel_specs:
        for statistics_row, color in STAT_COMBOS_SCALE:
            label = get_stat_label_short(statistics_row)
            color_shades = _nbar_shades(color)
            for j, tag_mock in enumerate(nbar_tags):
                c = color_shades[j]
                # Stat labels only on the fiducial nbar (mid shade) to avoid clutter.
                line_label = label if tag_mock == TAG_MOCK_SHAME else None
                const_val = None if bispec_sweep is None else _constant_fob3_on_sweep(
                    statistics_row,
                    bispec_sweep=bispec_sweep,
                    tag_mock=tag_mock,
                    report_missing=report_missing,
                )
                if const_val is not None:
                    ax.axhline(
                        const_val / ref3,
                        color=c,
                        lw=1.2,
                        ls="-",
                        alpha=0.95,
                        label=line_label,
                        zorder=1,
                    )
                    continue
                xs, ys = sweep_fn(
                    statistics_row, tag_mock=tag_mock, report_missing=report_missing,
                )
                if xs.size == 0:
                    print(
                        f"MISSING all FoB3 points | panel={xlabel} | stats={label} | "
                        f"nbar={tag_mock}"
                    )
                    continue
                order = np.argsort(xs)
                xs, ys = xs[order], ys[order] / ref3
                ax.plot(
                    xs, ys, color=c, ls="-", marker="o", lw=1.3, ms=5,
                    label=line_label, zorder=2 + j,
                )
        ax.set_xlabel(xlabel, fontsize=14)

    for ax, k_fid in zip(axes, (KCUT_FID_B, KCUT_FID_PGM)):
        if k_fid is not None:
            ax.axvline(k_fid, color="0.6", ls="--", lw=1.0, zorder=0)
        ax.set_xlim(*KMAX_XLIM)
        ax.tick_params(labelsize=12)
        ax.axhline(1.0, color="0.35", ls=":", lw=1.0, zorder=0)
    ylab = FOB3_YLABEL if ylabel is None else ylabel
    for ax in axes:
        ax.set_ylabel(ylab, fontsize=14)
    axes[0].set_ylim(0.0, 2.5)

    handles_stat_raw, labels_stat = axes[0].get_legend_handles_labels()
    handles_stat = [
        Line2D([0], [0], color=h.get_color(), ls="-", lw=2.0)
        for h in handles_stat_raw
    ]
    handles_nbar = [
        Line2D([0], [0], color=nbar_legend_shades[j], ls="-", lw=2.0)
        for j, _t in enumerate(nbar_tags)
    ]
    labels_nbar = [NBAR_LABELS[t] for t in nbar_tags]
    # Stats upper-left / n̄ upper-right on bottom panel; slightly smaller & higher.
    leg_stat = axes[1].legend(
        handles_stat, labels_stat,
        fontsize=12, loc="upper left", bbox_to_anchor=(0.0, 1.02),
        labelcolor="black", frameon=False,
    )
    axes[1].add_artist(leg_stat)
    axes[1].legend(
        handles_nbar, labels_nbar,
        fontsize=12, loc="upper right", bbox_to_anchor=(1.0, 1.02),
        labelcolor="black", frameon=False,
    )
    fig.tight_layout()
    if save_name is not None:
        save_figure(fig, save_name)
    plt.show()


# Keep notebook-era alias
plot_scale_fob3_shame_nbars = plot_fig8_scale_dependence_fob3_nbars


# =============================================================================
# Fig 9 — Overall k_max FoM for Ωc, σ8, b1 (3 panels)
# =============================================================================

def plot_fig9_scale_dependence_overall_kmax_fom3_nbars(
    *,
    test_mode="shame",
    nbar_tags=None,
    save_name="fig9_scale_dependence_fom_nbars",
    report_missing=False,
    k_members=None,
):
    """Ensemble overall k_max marginal FoM for Ωc, σ8, b1 — 3-panel (8-19 style).
    k_members=None → N_ENSEMBLE_K ensemble (paper); k_members=1 → top model only."""
    fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
    nbar_tags = nbar_tags or NBAR_TAGS_SCALE

    for ax, param_key in zip(axes, FOB_KEYS):
        for statistics_row, color in STAT_COMBOS_OVERALL:
            label = get_stat_label_short(statistics_row)
            color_shades = _nbar_shades(color)
            for j, tag_mock_iter in enumerate(nbar_tags):
                c = color_shades[j]
                line_label = label if tag_mock_iter == TAG_MOCK_SHAME else None
                xs, ys = _overall_kmax_fom_marg_ensemble(
                    statistics_row, param_key, test_mode=test_mode,
                    tag_mock=tag_mock_iter, report_missing=report_missing, k_members=k_members,
                )
                if xs.size == 0:
                    continue
                order = np.argsort(xs)
                xs, ys = xs[order], ys[order]
                ax.plot(
                    xs, ys, color=c, ls="-", marker="o", lw=1.3, ms=5,
                    label=line_label, zorder=2 + j,
                )
        for k_cap in KCUTS_OVERALL_CAP_LINES:
            ax.axvline(k_cap, color="0.6", ls="--", lw=1.0, zorder=0)
        ax.set_ylabel(FOM_MARG_LABELS[param_key], fontsize=14)
        ax.set_yscale("log")
        ax.set_xlim(*KMAX_XLIM)
        ax.tick_params(labelsize=12)

    axes[-1].set_xlabel(KMAX_OVERALL_XLABEL, fontsize=12)

    handles_stat_raw, labels_stat = axes[0].get_legend_handles_labels()
    handles_stat = [
        Line2D([0], [0], color=h.get_color(), ls="-", lw=2.0, marker="o", ms=5)
        for h in handles_stat_raw
    ]
    nbar_legend_shades = _nbar_shades("0.25")
    handles_nbar = [
        Line2D([0], [0], color=nbar_legend_shades[j], ls="-", lw=2.0, marker="o", ms=5)
        for j, _t in enumerate(nbar_tags)
    ]
    labels_nbar = [NBAR_LABELS[t] for t in nbar_tags]
    # Stats upper-left / n̄ lower-right on top panel (8-19 ensemble style).
    leg_stat = axes[0].legend(
        handles_stat, labels_stat,
        fontsize=12, loc="upper left",
        labelcolor="black", frameon=False,
    )
    axes[0].add_artist(leg_stat)
    axes[0].legend(
        handles_nbar, labels_nbar,
        fontsize=12, loc="lower right",
        labelcolor="black", frameon=False,
        title=r"$\bar n$", title_fontsize=12,
    )
    fig.tight_layout()
    if save_name is not None:
        save_figure(fig, save_name)
    plt.show()


# Keep notebook-era aliases
plot_scale_overall_kmax_fom_joint_ensemble = plot_fig9_scale_dependence_overall_kmax_fom3_nbars
plot_fig8b_scale_dependence_overall_kmax_fom3d_full_nbars = (
    plot_fig9_scale_dependence_overall_kmax_fom3_nbars
)


# =============================================================================
# Fig 10 — Convergence Pgg+Pgm+B (3D FoM/FoB)
# =============================================================================

def _conv_cache_suffix(k_members):
    """Cache suffix for the coverage grid: K=3 ensemble (paper) or top-1 model, and the coverage row subset."""
    sub = f"_{CONV_COVERAGE_SUBSET}" if CONV_COVERAGE_SUBSET else ""
    if k_members == 1:
        # first-version mode: grid still filling in, so never cache (see load_or_build)
        return "_top_ip" + sub + ("_partial" if eku.ALLOW_PARTIAL_ENSEMBLES else "")
    return eku.ensemble_cache_tag(k_members or N_ENSEMBLE_K) + "_ip" + sub


def plot_fig10_convergence_pgg_b_pgm(save_name="fig10_convergence_pgg_b_pgm", *, k_members=None):
    """k_members=None → K=3 ensemble (paper); k_members=1 → top model only."""
    df_conv_full = load_or_build(
        f"df_conv_pk_pgm_bispec{TAG_MASKS_FULL_CONV}_b1phys_err" + _conv_cache_suffix(k_members),
        lambda: collect_coverage_grid(
            STATISTICS_FULL_CONV, TAG_MASKS_FULL_CONV, n_cosmo_arr, bx_arr,
            k_members=k_members,
        ),
    )
    print(f"$P_{{gg}}+P_{{gm}}+B_{{ggg}}$: {len(df_conv_full)} grid points loaded")
    if not df_conv_full.empty and "status" in df_conv_full.columns:
        print(df_conv_full["status"].value_counts().to_dict())
    plot_conv_fom3d_fob3_nsims(
        df_conv_full,
        COLORS_FID[3],
        save_name=save_name,
    )
    return df_conv_full


# =============================================================================
# Fig 11 — Convergence all stat combos
# =============================================================================

def plot_fig11_convergence_all_combos(save_name="fig11_convergence_all_combos", *, k_members=None):
    """k_members=None → K=3 ensemble (paper); k_members=1 → top model only."""
    frames = []
    for statistics, tag_masks, label in zip(
        STATISTICS_ARR_FID, TAGS_MASK_FID,
        [utils_plot.get_stat_label(s) for s in STATISTICS_ARR_FID],
    ):
        cache_name = (
            "df_conv_" + "_".join(statistics) + (tag_masks or "_nomask")
            + "_b1phys_err" + _conv_cache_suffix(k_members)
        )
        df = load_or_build(
            cache_name,
            lambda s=statistics, m=tag_masks: collect_coverage_grid(
                s, m, n_cosmo_arr, bx_arr, k_members=k_members,
            ),
        )
        if df.empty:
            print(f"No coverage grid for {label}")
            continue
        df = df.copy()
        df["stat_combo"] = label
        frames.append(df)
        n_inc = int((df["status"] != "complete").sum()) if "status" in df.columns else 0
        print(f"{label}: {len(df)} grid points loaded ({n_inc} incomplete)")
    df_conv_all = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    plot_conv_all_combos_nsims(df_conv_all, save_name=save_name)
    return df_conv_all


# =============================================================================
# Appendix A — mean vs indiv
# =============================================================================

def _overlay_mean_of_means(
    fig, theta_bar, *, color=None, ls="-", lw=LW_MEAN_MARK_A, ms=3.5,
    marker="o", zorder=100, label=None, add_legend=True,
    legend_bbox_to_anchor=(1.5, 0.8),
):
    """Mark a mean: vertical line on 1D diagonal; marker on 2D panels (no Truth crosshairs)."""
    if fig is None:
        return
    if color is None:
        color = COLOR_RECENTERED
    if label is None:
        label = LABEL_MEAN_OF_MEANS_A
    theta_bar = np.asarray(theta_bar, dtype=float).reshape(-1)
    axes_grid = {}
    for ax in fig.axes:
        spec = ax.get_subplotspec()
        if spec is None:
            continue
        r0, r1 = spec.rowspan.start, spec.rowspan.stop
        c0, c1 = spec.colspan.start, spec.colspan.stop
        if (r1 - r0) != 1 or (c1 - c0) != 1:
            continue
        axes_grid[(r0, c0)] = ax
    if not axes_grid:
        return
    n_ax = max(r for r, _ in axes_grid) + 1
    for i in range(n_ax):
        for j in range(i + 1):
            ax = axes_grid.get((i, j))
            if ax is None or j >= len(theta_bar) or i >= len(theta_bar):
                continue
            if i == j:
                ax.axvline(theta_bar[j], color=color, ls=ls, lw=lw, zorder=zorder)
            else:
                ax.plot(
                    theta_bar[j], theta_bar[i],
                    linestyle="none", marker=marker, markersize=ms,
                    color=color, markeredgecolor=color, zorder=zorder,
                )

    if not add_legend:
        return
    handle = Line2D(
        [0], [0],
        color=color, ls=ls, lw=lw,
        marker=marker, markersize=ms,
        markerfacecolor=color, markeredgecolor=color,
    )
    ax_leg = next((ax for ax in fig.axes if ax.get_legend() is not None), None)
    if ax_leg is None:
        fig.legend(
            [handle], [label],
            loc="upper left", frameon=False, fontsize=10,
        )
        return
    old = ax_leg.get_legend()
    handles = list(old.legend_handles) + [handle]
    labels = [t.get_text() for t in old.get_texts()] + [label]
    keep = [(h, lab) for h, lab in zip(handles, labels) if lab and not lab.startswith("_")]
    if not keep:
        return
    handles, labels = zip(*keep)
    old.remove()
    leg_kwargs = dict(loc="upper left", fontsize=10, frameon=False)
    if legend_bbox_to_anchor is not None:
        leg_kwargs["bbox_to_anchor"] = legend_bbox_to_anchor
    ax_leg.legend(handles, labels, **leg_kwargs)


def _set_figA_legend(fig, *, color_mean, bbox_to_anchor, fontsize=10):
    """Explicit fig-A legend: random indivs first; remaining entries in draw/add order."""
    if fig is None:
        return
    # Remove any ChainConsumer / overlay legends.
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()
    handles = [
        Line2D([0], [0], color=COLOR_RAND, ls="-", lw=LW_RAND_A),
        Line2D([0], [0], color=color_mean, ls="-", lw=LW_MEAN_A),
        Line2D([0], [0], color=COLOR_RECENTERED, ls="-", lw=LW_RECENTERED_A),
        Line2D(
            [0], [0], color=color_mean, ls="-", lw=LW_MEAN_MARK_A,
            marker="x", markersize=5.5,
            markerfacecolor=color_mean, markeredgecolor=color_mean,
        ),
        Line2D(
            [0], [0], color=COLOR_RECENTERED, ls="-", lw=LW_MEAN_MARK_A,
            marker="o", markersize=3.5,
            markerfacecolor=COLOR_RECENTERED, markeredgecolor=COLOR_RECENTERED,
        ),
    ]
    labels = [
        LABEL_RAND_A,
        LABEL_MEAN_A,
        LABEL_RECENTERED_A,
        LABEL_MEAN_INF_A,
        LABEL_MEAN_OF_MEANS_A,
    ]
    # Place on the upper-left triangle axes (same host ChainConsumer uses).
    ax_leg = fig.axes[0] if fig.axes else None
    if ax_leg is None:
        return
    ax_leg.legend(
        handles, labels,
        loc="upper left",
        bbox_to_anchor=bbox_to_anchor,
        fontsize=fontsize,
        frameon=False,
        labelcolor="black",
    )


def plot_figA_mean_vs_indiv_means_contours(
    save_name="figA_mean_vs_indiv_means_contours", *, param_names=None,
):
    """A1 style with K=3 ensemble: CV-mean mix + grey rand + brown recentered + θ̄. Default: the key parameters."""
    param_names = list(param_names or PARAM_NAMES_ZOOM)
    statistics_row = list(STATISTICS_FULL_ROW)
    tag_masks_row = TAG_MASK_FULL
    color_mean = COLORS_FID[3]
    loc_leg = LOC_LEGEND_A

    # Ensemble CV-mean mixture (colored contour).
    mix_rp, missing_mean = load_ensemble_member_samples(
        statistics_row, tag_masks_row,
        test_mode="cvmean", k_members=N_ENSEMBLE_K, n_total=CONTOUR_N_DRAWS,
    )
    if mix_rp is None:
        raise FileNotFoundError(
            "ensemble CV-mean missing: " + "; ".join(missing_mean)
        )
    fn_pn = model_dir(statistics_row, tag_masks_row, 0) / "param_names.txt"
    names_rp = list(np.loadtxt(fn_pn, dtype=str))
    mix_u, names_u = utils_inference.unreparameterize_theta(mix_rp, names_rp, strict=False)
    names_u = list(names_u)
    i_zoom = [names_u.index(pn) for pn in param_names]
    mean_samples = mix_u[:, i_zoom] if mix_u.ndim == 2 else mix_u[:, 0, i_zoom]
    theta_mean_inf = np.nanmean(mean_samples, axis=0)

    def _build_a1_ensemble_recentered():
        """Stack K cvindiv chains → recenter pooled posterior."""
        samples_3d, missing = load_ensemble_member_samples(
            statistics_row, tag_masks_row,
            test_mode="cvindiv", k_members=N_ENSEMBLE_K,
        )
        if samples_3d is None:
            raise FileNotFoundError(
                "ensemble cvindiv missing: " + "; ".join(missing)
            )
        samples_u, names_su = utils_inference.unreparameterize_theta(
            samples_3d, names_rp, strict=False,
        )
        names_su = list(names_su)
        i_z = [names_su.index(pn) for pn in param_names]
        samples_zoom = samples_u[:, :, i_z]
        theta_hat = np.nanmean(samples_zoom, axis=0)
        finite_obs = np.all(np.isfinite(theta_hat), axis=1)
        theta_hat = theta_hat[finite_obs]
        samples_zoom_ok = samples_zoom[:, finite_obs, :]
        n_obs_ok = theta_hat.shape[0]
        theta_bar = np.mean(theta_hat, axis=0)
        n_draw = samples_zoom_ok.shape[0]
        k = min(int(K_PER_OBS), n_draw)
        draw_idx = np.random.default_rng(42).choice(n_draw, size=k, replace=False)
        s_tilde = (
            samples_zoom_ok[draw_idx]
            - theta_hat[None, :, :]
            + theta_bar[None, None, :]
        )
        pooled_recentered = s_tilde.reshape(k * n_obs_ok, len(param_names))
        return dict(
            samples_zoom=samples_zoom_ok,
            theta_hat=theta_hat,
            theta_bar=theta_bar,
            pooled_recentered=pooled_recentered,
            k=k,
        )

    _a1 = load_or_build(
        "figA1" + eku.ensemble_cache_tag() + f"_recentered_pk_pgm_bispec_k{K_PER_OBS}_" + "-".join(param_names),
        _build_a1_ensemble_recentered,
    )
    samples_zoom = _a1["samples_zoom"]
    theta_bar = _a1["theta_bar"]
    pooled_recentered = _a1["pooled_recentered"]
    print(
        f"ensemble A1 (K={N_ENSEMBLE_K}): "
        f"n_obs={samples_zoom.shape[1]}, "
        f"pooled recentered={pooled_recentered.shape[0]} "
        f"(× k={_a1['k']} draws/obs)"
    )

    # Thin grey random individual posteriors from stacked ensemble.
    n_obs_avail = samples_zoom.shape[1]
    obs_idx = np.random.default_rng(7).choice(
        n_obs_avail, size=min(N_RAND_A, n_obs_avail), replace=False,
    )
    rand_samples = [samples_zoom[:, j, :] for j in obs_idx]
    n_extra = len(rand_samples)
    print(f"overlaying {n_extra} random indiv. posteriors, obs_idx={obs_idx}")
    # Every chain at the CV-mean draw count, so all get the same KDE bandwidth (with ChainConsumer's own KDE the 500k
    # pooled recentered draws looked ~15% (1D) / 20% (2D) narrower relative to the 10k CV-mean mixture; 2026-12-09)
    rng_sub = np.random.default_rng(11)

    def _subsample(s):
        s = s[np.all(np.isfinite(s), axis=1)]
        return s[rng_sub.choice(len(s), size=min(CONTOUR_N_DRAWS, len(s)), replace=False)]

    rand_samples = [_subsample(s) for s in rand_samples]
    pooled_recentered = _subsample(pooled_recentered)

    _, _, _, _, _, theta_full, _, param_vary = setup_fixed_mean_test()
    theta_show = np.array([theta_full[param_vary.index(pn)] for pn in param_names])

    colors = [color_mean] + [COLOR_RAND] * n_extra + [COLOR_RECENTERED]
    labels = (
        [LABEL_MEAN_A, LABEL_RAND_A]
        + [f"_rand{i}" for i in range(1, n_extra)]
        + [LABEL_RECENTERED_A]
    )
    shades = [True] + [False] * n_extra + [False]  # 2D fill: mean only
    # 1D: mean keeps bar shade; brown recentered is outline-only (match 2D contours)
    bar_shades = [True] + [False] * n_extra + [False]
    linewidths = [LW_MEAN_A] + [LW_RAND_A] * n_extra + [LW_RECENTERED_A]
    smoothing = _contour_smoothing(n_extra + 2)   # KDE contours, as the other contour figures
    smooths, bins_list, kdes = smoothing["smooths"], smoothing["bins_list"], smoothing["kdes"]
    # Suppress ChainConsumer legend; we build it explicitly (rand first).
    show_label_in_legend = [False] * (n_extra + 2)
    samples_list = (
        [(mean_samples, list(param_names))]
        + [(s, list(param_names)) for s in rand_samples]
        + [(pooled_recentered, list(param_names))]
    )
    n_contours = len(colors)
    tags_dummy = [f"_ensA{i}" for i in range(n_contours)]

    fig = plotter.plot_contours_inf(
        param_names=param_names, idx_obs=idx_obs, theta_obs_true=theta_show,
        inf_methods=["sbi"] * n_contours,
        tags_inf=tags_dummy,
        tags_test=[None] * n_contours,
        colors=colors,
        labels=labels,
        shades=shades,
        bar_shades=bar_shades,
        linewidths=linewidths,
        smooths=smooths,
        bins_list=bins_list,
        kdes=kdes,
        show_label_in_legend=show_label_in_legend,
        fontsize_legend=10,
        legend_location=None,
        legend_loc=None,
        loc_legend=loc_leg,
        title=None,
        extents=_contour_extents(param_names, EXTENTS_A),
        figsize=_corner_figsize(param_names),
        unreparameterize=False,  # already physical
        samples_list=samples_list,
        show=False,
    )
    # Magenta X / vline for inference-on-mean posterior mean (under brown).
    _overlay_mean_of_means(
        fig, theta_mean_inf, color=color_mean, ls="-", lw=LW_MEAN_MARK_A,
        marker="x", ms=5.5, zorder=90,
        label=LABEL_MEAN_INF_A, add_legend=False,
    )
    # Brown θ̄ (mean of individual posterior means) on top.
    _overlay_mean_of_means(
        fig, theta_bar, color=COLOR_RECENTERED, ls="-", lw=LW_MEAN_MARK_A,
        marker="o", ms=3.5, zorder=100,
        add_legend=False,
    )
    _set_figA_legend(fig, color_mean=color_mean, bbox_to_anchor=loc_leg, fontsize=10)
    if fig is not None:
        for ax in fig.axes:
            ax.xaxis.label.set_fontsize(14)
            ax.yaxis.label.set_fontsize(14)
            ax.tick_params(labelsize=12)
            if ax.get_title():
                ax.title.set_fontsize(12)
        save_figure(fig, save_name)
    plt.show()


# =============================================================================
# Appendix B — full posteriors
# =============================================================================

def plot_figB_shame_full_posteriors(save_name="figB_shame_full_posteriors"):
    tags_inf, labels, colors, tags_test, keep, param_vary, _ = setup_shame_test()
    theta_dict = data_loader.load_params_ood(DATA_MODE_TEST_SHAME, TAG_MOCK_SHAME)
    theta_obs_full = np.array([theta_dict.get(pn, np.nan) for pn in param_vary])
    # 55 small panels: half the contour draws and a coarser KDE grid (~3.5 min)
    samples_list, labels_e, colors_e, tags_e, _ = load_fiducial_ensemble_samples_list(
        test_mode="shame", tag_mock=TAG_MOCK_SHAME, n_total=CONTOUR_N_DRAWS // 2,
    )
    extents_all = {
        **genp.get_bounds("cosmo"), **genp.get_bounds("bias"),
        **genp.get_bounds("Anoise", anoise_option=ANOISE_OPTION),
    }
    extents_all["b1"] = extents_contours["b1"]
    # Truth for all params except Laplacian bias (b_lap / bl); keep b1, b2, bs2.
    truth_exclude = {"bl"}
    truth_loc = {
        pn: float(theta_obs_full[param_vary.index(pn)])
        for pn in param_vary
        if pn not in truth_exclude and np.isfinite(theta_obs_full[param_vary.index(pn)])
    }
    # Legend placement matches 6-11 paper notebook: loc_legend=(-3, 0.9).
    fig = plotter.plot_contours_inf(
        param_names=list(param_vary), idx_obs=idx_obs,
        theta_obs_true=None,
        add_truth=True,
        truth_locations=[truth_loc],
        truth_colors=["k"],
        inf_methods=["sbi"] * len(samples_list),
        tags_inf=tags_e, tags_test=[""] * len(samples_list),
        colors=colors_e, labels=labels_e,
        title=None, extents=extents_all, figsize=FIGSIZE_ALL_PARAMS,
        fontsize_legend=16,
        legend_location=None,
        legend_loc=None,
        loc_legend=(-3, 0.9),
        unreparameterize=True,
        samples_list=samples_list,
        **_contour_smoothing(len(samples_list), grid=30),
        show=False,
    )
    if fig is not None:
        save_figure(fig, save_name)
    plt.show()


# =============================================================================
# Fig C — Network scatter: seeds of the top setting vs top-3 hyperparameter settings
# =============================================================================

SEEDHP_GROUPS = {   # group: member suffixes on the top setting's model dir ("" = top setting, seed 0)
    "seeds": ["", "_seed1", "_seed2"],
    "settings": ["", "_nbest1", "_nbest2"],
}
SEEDHP_COLOR_SETTINGS = "#1F2F6B"   # navy: top-3 settings (seeds use the paper color of each combo)
SEEDHP_KEY3 = ["omega_cold", "sigma8_cold", "b1"]
SEEDHP_COVERAGE_SUBSET = "inner500"
SEEDHP_CRED = np.linspace(0, 1, 51)


def _seedhp_dir(statistics, mask, member):
    return Path(str(model_dir(statistics, mask, 0)) + member)


def _seedhp_key3(samples, param_names):
    """(..., n_params) samples in NPE coordinates -> (..., 3) physical (Ω_c, σ8, b1)."""
    s, names = ui.unreparameterize_theta(np.asarray(samples, dtype=np.float64), list(param_names), strict=False)
    names = list(names)
    return s[..., [names.index(k) for k in SEEDHP_KEY3]]


def _seedhp_mix(arrs, seed=0):
    """Equal-weight mixture over the first (sample) axis."""
    rng = np.random.default_rng(seed)
    n = min(a.shape[0] for a in arrs) // len(arrs)
    return np.concatenate([a[rng.choice(a.shape[0], n, replace=False)] for a in arrs], axis=0)


def _seedhp_fob3(s, truth):
    diff = s.mean(axis=0) - truth
    return float(np.sqrt(diff @ np.linalg.solve(np.cov(s, rowvar=False), diff))) / fob_chi2_sqrt_limit(3)


def _seedhp_coverage_delta(s, truth):
    """Mean over credibility levels and (Ω_c, σ8, b1) of (empirical coverage − credibility) of central
    intervals; + = conservative, − = overconfident. s: (n_samples, n_obs, 3), truth: (n_obs, 3)."""
    a = 2 * np.abs((s < truth[None]).mean(axis=0) - 0.5)
    pp = np.stack([(a[:, j][:, None] <= SEEDHP_CRED[None]).mean(axis=0) for j in range(3)])
    return float((pp - SEEDHP_CRED[None]).mean())


def _build_seedhp_metrics(configs=None):
    """Per network and per 3-member mixture: best validation NLL, SHAMe FoB(Ω_c, σ8, b1) at the fiducial n̄,
    and the coverage summary on the inner500 rows of the v2 coverage set. configs: (statistics, mask) pairs
    (default FIDUCIAL_CONFIGS)."""
    truth_shame = data_loader.load_params_ood("shame", TAG_MOCK_SHAME)
    truth_shame = np.array([float(truth_shame[k]) for k in SEEDHP_KEY3])
    dir_params = REPO_ROOT / "data" / "params"
    idxs = np.load(dir_params / f"idxs_obs{TAG_PARAMS_TEST_COV}_{SEEDHP_COVERAGE_SUBSET}.npy")
    cosmo = pd.read_csv(dir_params / f"params_lh{TAG_PARAMS_TEST_COV}.txt", index_col=0)
    bias = pd.read_csv(dir_params / f"params_lh{TAG_BIASPARAMS_TEST_COV}.txt", index_col=0)
    truth_cov = np.stack([cosmo.loc[idxs, "omega_cold"], cosmo.loc[idxs, "sigma8_cold"], bias.loc[idxs, "b1"]], axis=1)
    members = sorted(set(sum(SEEDHP_GROUPS.values(), [])))
    out = {}
    for statistics, mask in (configs or FIDUCIAL_CONFIGS):
        combo = get_stat_label_short(statistics)
        shame, cov = {}, {}
        # a combo is shown only when all 5 networks have their tests (left blank otherwise)
        missing = []
        for m in members:
            d = _seedhp_dir(statistics, mask, m)
            sub = "" if m == "" else f"_{SEEDHP_COVERAGE_SUBSET}"
            for fn_need in ("param_names.txt", "inference.p",
                            f"samples_test{eku.shame_test_tag(statistics, mask, TAG_MOCK_SHAME)}_pred.npy",
                            f"samples_test{eku.coverage_test_tag(statistics, mask)}{sub}_pred.npy"):
                if not (d / fn_need).is_file():
                    missing.append(f"{m or 'top,seed0'}: {fn_need.split('_pk')[0] if 'samples' in fn_need else fn_need}"
                                   + (" (shame)" if "shame" in fn_need else " (coverage)" if "coverage" in fn_need else ""))
        if missing:
            print(f"Fig C: {combo} left out, missing: " + "; ".join(missing))
            eku.log_partial(("seeds/settings", "_".join(statistics), mask, "figC", "left out"), 0, len(members))
            continue
        for m in members:
            d = _seedhp_dir(statistics, mask, m)
            names = np.loadtxt(d / "param_names.txt", dtype=str)
            with open(d / "inference.p", "rb") as f:
                val_nll = float(pickle.load(f)._summary["best_validation_loss"][-1])
            s = np.load(d / f"samples_test{eku.shame_test_tag(statistics, mask, TAG_MOCK_SHAME)}_pred.npy")
            shame[m] = _seedhp_key3(s[:, 0, :] if s.ndim == 3 else s, names)
            # the top setting, seed 0 runs all 1000 coverage rows (Figs 4/5); the others run only inner500
            sub = "" if m == "" else f"_{SEEDHP_COVERAGE_SUBSET}"
            s = np.load(d / f"samples_test{eku.coverage_test_tag(statistics, mask)}{sub}_pred.npy", mmap_mode="r")
            cov[m] = _seedhp_key3(s[:, idxs] if m == "" else s, names)
            out[(combo, m)] = {"val_nll": val_nll, "fob3": _seedhp_fob3(shame[m], truth_shame),
                               "cov_delta": _seedhp_coverage_delta(cov[m], truth_cov)}
        for group, ms in SEEDHP_GROUPS.items():
            out[(combo, f"mix_{group}")] = {
                "val_nll": np.nan,
                "fob3": _seedhp_fob3(_seedhp_mix([shame[m] for m in ms]), truth_shame),
                "cov_delta": _seedhp_coverage_delta(_seedhp_mix([cov[m] for m in ms]), truth_cov)}
    return out


@contextlib.contextmanager
def _old_pgm_fiducial_models():
    """Model names of the old P_gm fiducial (kpgm0.24 sweep): plain ``_best-rand16`` (no ``-topkpgm0.37``)."""
    old = gci.SWEEP_SOURCE_TAGS
    gci.SWEEP_SOURCE_TAGS = {}
    try:
        yield
    finally:
        gci.SWEEP_SOURCE_TAGS = old


def plot_figC_seed_vs_hparam_scatter(save_name="figC_seed_vs_hparam_scatter", *, old_pgm_fiducial=False):
    """Appendix: network-to-network scatter at the fiducial cuts, for each statistic combination. Left of each
    combo: the top hyperparameter setting trained with seeds 0, 1, 2 (filled circles, paper color). Right: the
    top-3 settings of the sweep at seed 0 (open navy squares). Both groups share the top setting, seed 0.
    Horizontal bars are the equal-weight 3-member mixtures. Panels: best validation NLL relative to the top
    setting, seed 0; SHAMe FoB(Ω_c, σ8, b1) at the fiducial n̄; mean (coverage − credibility) on inner500.

    old_pgm_fiducial=True: the P_gm combos at the old kpgm0.24 fiducial with their kpgm0.24-sweep networks (complete
    there); P and P+B are the same networks either way. For a first version while the kpgm0.37 seeds/settings run."""
    configs = FIDUCIAL_CONFIGS
    if old_pgm_fiducial:
        configs = [(s, m.replace("_kpgm0.37", "_kpgm0.24")) for s, m in FIDUCIAL_CONFIGS]
    with (_old_pgm_fiducial_models() if old_pgm_fiducial else contextlib.nullcontext()):
        metrics = load_or_build(f"figC_seed_vs_hparam{TAG_SWEEP}" + "".join(m for _, m in configs[-1:])
                                + ("_oldpgmfid" if old_pgm_fiducial else "")
                                + ("_partial" if eku.ALLOW_PARTIAL_ENSEMBLES else ""),  # first versions: never cached
                                lambda: _build_seedhp_metrics(configs))
    combos = [get_stat_label_short(s) for s, _ in configs]
    panels = [
        ("val_nll", r"$\Delta$ best validation NLL" + "\n(vs. top setting, seed 0)", None),
        ("fob3", r"SHAMe FoB($\Omega_{\rm m}$, $\sigma_8$, $b_1$) / 1$\sigma$", 1.0),
        ("cov_delta", "coverage $-$ credibility\n" + r"(mean over levels, $\Omega_{\rm m}$, $\sigma_8$, $b_1$)", 0.0),
    ]
    offsets = {"seeds": -0.17, "settings": 0.17}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (key, ylabel, yref) in zip(axes, panels):
        for i, combo in enumerate(combos):
            if (combo, "") not in metrics:  # left out: not all networks have their tests yet
                continue
            ref = metrics[(combo, "")]["val_nll"] if key == "val_nll" else 0.0
            for group, ms in SEEDHP_GROUPS.items():
                x = i + offsets[group]
                y = np.array([metrics[(combo, m)][key] for m in ms]) - ref
                if group == "seeds":
                    ax.scatter(np.full(len(y), x), y, s=34, color=COLORS_FID[i], edgecolor="k", lw=0.4, zorder=3)
                else:
                    ax.scatter(np.full(len(y), x), y, s=34, marker="s", facecolor="none",
                               edgecolor=SEEDHP_COLOR_SETTINGS, lw=1.3, zorder=3)
                y_mix = metrics[(combo, f"mix_{group}")][key]
                if np.isfinite(y_mix):
                    ax.hlines(y_mix - ref, x - 0.12, x + 0.12, lw=2.6, zorder=4,
                              color=COLORS_FID[i] if group == "seeds" else SEEDHP_COLOR_SETTINGS)
        if yref is not None:
            ax.axhline(yref, color="0.5", ls=":", lw=1.0, zorder=0)
        ax.axhline(0.0, color="0.85", lw=0.8, zorder=0) if key == "val_nll" else None
        ax.set_xticks(range(len(combos)), [c.replace(" + ", "\n+ ") for c in combos], fontsize=10)
        ax.set_xlim(-0.5, len(combos) - 0.5)
        ax.set_ylabel(ylabel, fontsize=11)
        for i in range(1, len(combos)):
            ax.axvline(i - 0.5, color="0.92", lw=0.8, zorder=0)
    axes[1].set_ylim(bottom=0)
    handles = [
        Line2D([0], [0], marker="o", ls="none", markerfacecolor="0.6", markeredgecolor="k", markeredgewidth=0.4,
               markersize=7, label="top setting, seeds 0, 1, 2"),
        Line2D([0], [0], marker="s", ls="none", markerfacecolor="none", markeredgecolor=SEEDHP_COLOR_SETTINGS,
               markeredgewidth=1.3, markersize=7, label="top-3 settings, seed 0"),
        Line2D([0], [0], color="0.4", lw=2.6, label="3-member mixture"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=3, frameon=False, fontsize=11)
    fig.tight_layout()
    save_figure(fig, save_name)
    rows = [{"combo": c, "model": m.strip("_") or "top, seed 0", **v} for (c, m), v in metrics.items()]
    return fig, pd.DataFrame(rows).set_index(["combo", "model"])


# =============================================================================
# Fig C (appendix, 2026-11-24 layout): sweep ranking at the fiducial cut (ensemble members vs seed scatter) and at
# k_max^B = 0.11 (hyperparameter transfer), full combo P+P_gm+B
# =============================================================================
# Best validation NLLs are parsed from the job logs (each inference.p is ~70 MB): sweep logs name the sweep's train
# config, the W&B run id and the chunked-training lines "epoch N: val loss X (best Y, ...)"; training logs name their
# train config. Requeued jobs append to the same log, so the last "best" is the network's best. Same parsing as the
# shared helpers of notebooks/2026-11-19_v2_checks_networks_cuts.ipynb (§1.1, §2.2).
LOG_DIR_V2 = Path("/scratch/kstoreyf/muchisimocks/logs_v2")
FIGC_KB_TRANSFER = 0.11
FIGC_NLL_RANGE = 1.0   # y range above the best trial (nats); worse trials are drawn at the top edge
FIGC_SETTINGS = {"": "setting 1", "_nbest1": "setting 2", "_nbest2": "setting 3"}   # best_runs.txt lines 0-2
FIGC_COLORS = {"setting 1": "#2a78d6", "setting 2": "#eb6834", "setting 3": "#1baf7a"}
FIGC_MARKERS = {"setting 1": "o", "setting 2": "s", "setting 3": "^"}
_RE_BEST = re.compile(r"epoch (\d+): val loss \S+ \(best (\S+),")


# Replacement for a retired sweep trial, per sweep dir: the replacement draw in the sweep's own W&B sweep never ran
# (W&B still counted the deleted run toward run_cap), so the first draw of the ext1 random extension (same search
# space; array task 0, chosen before its result was known) stands in for it. See SWEEP_SIZE_NOTE.md in the sweep dir.
FIGC_REPLACEMENT_TRIALS = {
    "sbi_muchisimocks_pk_pgm_bispec_kp0.37_kpgm0.37_kb0.24_p5_n10000_biasnoisenestv2_p9_n320000_noisefly_rp_bx32"
    "_ntrain10000_sweep-rand16": ("1kh0rd8b",),
}


def _figc_sweep_trials(dir_sweep, ext_sweeps=False):
    """Trials of one sweep (retired trials left out), sorted by best val NLL: DataFrame run, best_val_loss, done.
    ext_sweeps: also include the extension sweeps writing into the same dir (train yaml ..._ext{n}); False keeps the
    16 trials of the sweep itself, with FIGC_REPLACEMENT_TRIALS standing in for retired ones."""
    rows = {}
    for f in sorted(LOG_DIR_V2.glob("sweep_v2_*_[0-9]*_[0-9]*.out"), key=os.path.getmtime):
        t = f.read_text(errors="ignore").replace("\r", "\n")
        cfg = re.findall(r"^config_train_file: \S*/config_muchisimocks_(\S+)\.yaml", t, re.M)
        rid = re.findall(r"run-\d{8}_\d{6}-([a-z0-9]{8})", t)
        best = _RE_BEST.findall(t)
        if (cfg and rid and not ext_sweeps and re.search(r"_ext\d+$", cfg[-1])
                and rid[-1] not in FIGC_REPLACEMENT_TRIALS.get(dir_sweep.name, ())):
            continue
        if cfg and rid and best and "sbi_muchisimocks_" + re.sub(r"_ext\d+$", "", cfg[-1]) == dir_sweep.name:
            rows[rid[-1]] = {"run": rid[-1], "best_val_loss": float(best[-1][1])}
    d = pd.DataFrame(rows.values(), columns=["run", "best_val_loss"])
    fn_ret = dir_sweep / "retired_trials.csv"
    if fn_ret.is_file():
        d = d[~d["run"].isin(pd.read_csv(fn_ret)["run_id"])]
    d = d.assign(done=[(dir_sweep / r / "posterior.p").is_file() for r in d["run"]])
    return d.sort_values("best_val_loss").reset_index(drop=True)


# P+P_gm+B setting 3 was replaced 2026-11-24 (bydsd9rq -> zr8o6ys9) under the same _nbest2 names: its values are
# read only from the new job's logs (code_auxiliary/make_ppb_setting3_ext_rand16.py)
FIGC_SETTING3_LOGS = "train_ppb_setting3_ext_rand16-*.out"


def _figc_train_logs():
    """{train config name: (best val NLL, done)} over all training logs; the newest log for a config wins.
    P+P_gm+B _nbest2 configs only from FIGC_SETTING3_LOGS."""
    out = {}
    for f in sorted(LOG_DIR_V2.glob("train_*.out"), key=os.path.getmtime):
        t = f.read_text(errors="ignore").replace("\r", "\n")
        cfg = re.findall(r"^train: \S*config_muchisimocks_(\S+)\.yaml", t, re.M)
        best = _RE_BEST.findall(t)
        if cfg and cfg[-1].startswith("pk_pgm_bispec_") and "_nbest2" in cfg[-1] and not f.match(FIGC_SETTING3_LOGS):
            continue
        if cfg and best:
            out[cfg[-1]] = (float(best[-1][1]), "Saved model to" in t)
    return out


def plot_figC_sweep_ranking(save_name="figC_sweep_ranking", ext_sweeps=False):
    """Appendix C. Left: the -rand16 sweep at the fiducial cuts, trials sorted by best validation NLL; ranks 1-3 are
    the top-3 settings mixed in the ensemble, and open markers are their retrains with other seeds (seed scatter).
    Right: the sweep at k_max^B = 0.11 (other cuts fiducial), with the fiducial top-3 settings trained at that cut,
    drawn at the rank they would have among its trials (hyperparameter transfer). Full combo P+P_gm+B.
    Val NLLs compare only within a panel (the data vectors differ). ext_sweeps: include the extension sweeps
    (extra trials beyond the 16; see _figc_sweep_trials)."""
    statistics, mask_fid = FIDUCIAL_CONFIGS[-1]
    assert statistics == ["pk", "pgm", "bispec"], statistics
    kb_fid = eku.KCUT_FID_OVERALL_CAPS["bispec"]
    mask_tr = mask_fid.replace(data_loader.kcut_tag("bispec", kb_fid), data_loader.kcut_tag("bispec", FIGC_KB_TRANSFER))
    assert mask_tr != mask_fid, (mask_fid, mask_tr)
    best = best_tag(TAG_SWEEP, None, statistics)
    logs = _figc_train_logs()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, mask, title in ((axes[0], mask_fid, rf"fiducial cuts ($k_{{\rm max}}^B={kb_fid:.2f}$)"),
                            (axes[1], mask_tr, rf"$k_{{\rm max}}^B={FIGC_KB_TRANSFER:.2f}$ (transfer)")):
        name_best = model_dir(statistics, mask, 0).name          # sbi_..._best-rand16-topkpgm0.37[_seed1]
        name_best = name_best[: name_best.index(best) + len(best)]
        dir_sweep = dir_sbi / name_best.replace(best, "_sweep" + TAG_SWEEP)
        d = _figc_sweep_trials(dir_sweep, ext_sweeps=ext_sweeps)
        rank = np.arange(1, len(d) + 1)
        vl = d["best_val_loss"].values
        ax.plot(rank, np.minimum(vl, vl.min() + FIGC_NLL_RANGE), "-", color="0.8", lw=1, zorder=1)
        on_fid = mask == mask_fid
        grey = np.ones(len(d), bool)
        if on_fid:
            # the settings (best_runs.txt, set by hand 2026-11-24) are drawn in their colors; setting 3 (zr8o6ys9)
            # is an extension-sweep trial, not one of the 16, so it is placed at the rank it would have among them
            runs_set = (dir_sweep / "best_runs.txt").read_text().split()[:len(FIGC_SETTINGS)]
            grey = ~d["run"].isin(runs_set).values
            d_ext = _figc_sweep_trials(dir_sweep, ext_sweeps=True).set_index("run")["best_val_loss"]
        # zoom on the competitive trials; worse ones are drawn as carets on the top edge
        ytop = vl.min() + FIGC_NLL_RANGE
        off = vl > ytop
        ax.scatter(rank[grey & ~off], vl[grey & ~off], color="0.55", s=26, zorder=2,
                   label="sweep trials" if on_fid else None)
        ax.scatter(rank[grey & off], np.full((grey & off).sum(), ytop), marker="^", color="0.55", s=26, zorder=2,
                   clip_on=False)
        cfg_base = name_best[len("sbi_muchisimocks_"):]
        for i, (member, lab) in enumerate(FIGC_SETTINGS.items()):
            c, mk = FIGC_COLORS[lab], FIGC_MARKERS[lab]
            if on_fid:   # the settings themselves (seed 0) at their rank; other seeds at the same rank, offset
                rid = runs_set[i]
                if rid in d["run"].values:
                    rk, y, ext = int(np.flatnonzero(d["run"].values == rid)[0]) + 1, d_ext[rid], ""
                else:
                    y = d_ext[rid]
                    rk, ext = 1 + (vl < y).sum() - 0.5, " (extension sweep)"
                ax.scatter(rk, y, marker=mk, color=c, s=60, edgecolor="k", lw=0.5, zorder=4,
                           label=f"{lab}, seed 0{ext}")
                for j, seed in enumerate((1, 2)):
                    r = logs.get(cfg_base + member + f"_seed{seed}")
                    if r is not None:
                        ax.scatter(rk + 0.3 * (j + 1), r[0], marker=mk, facecolor="none", edgecolor=c, lw=1.5,
                                   s=60, zorder=4, label="other seeds (open)" if (i, j) == (0, 0) else None)
            else:        # fiducial settings trained at this cut: drawn at the rank they would have among the trials
                r = logs.get(cfg_base + member)
                if r is None:
                    print(f"Fig C: no training log for {cfg_base + member}")
                    continue
                rk = 1 + (vl < r[0]).sum()
                ax.scatter(rk - 0.5, r[0], marker=mk, color=c, s=60, edgecolor="k", lw=0.5, zorder=4,
                           label=f"fiducial {lab}")
        if not on_fid:   # top-3 region of the transfer sweep (on the fiducial panel the settings mark it)
            ax.axvline(3.5, color="0.5", ls=":", lw=1, zorder=0)
        ax.set_ylim(vl.min() - 0.08 * FIGC_NLL_RANGE, ytop)
        ax.set_title(title + f", {len(d)} trials", fontsize=12)
        ax.set_xlabel("rank in sweep", fontsize=12)
        ax.set_xticks(rank[::3])
        ax.tick_params(labelsize=11)
        ax.legend(fontsize=9.5, frameon=False, loc="upper left")
    axes[0].set_ylabel("best validation loss (NLL)", fontsize=12)
    fig.tight_layout()
    save_figure(fig, save_name)
    plt.show()
    return fig
