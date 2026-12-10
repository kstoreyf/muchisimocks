#!/usr/bin/env python3
"""Re-render selected paper figures (as notebooks/2026-11-22_paper_figures.ipynb does) without running the whole
notebook. PDFs go to figures/2026-11-22_paper_figures and figures/paper_figures_latest; a PNG preview of each goes to
--preview-dir (if given). The notebook's own output cells are not updated.
  sbatch --job-name=render_fig3_fig6 jobs/job_render_paper_figs.s fig3 fig6 [--preview-dir DIR]
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import ensemble_kmax_utils as eku  # noqa: E402
import plotter_figs as pf  # noqa: E402

FIGS = {"fig3": ("Fig 3", pf.plot_fig3_cosmic_variance_contours),
        "fig6": ("Fig 6", pf.plot_fig6_shame_contours)}

ap = argparse.ArgumentParser()
ap.add_argument("figs", nargs="+", choices=sorted(FIGS))
ap.add_argument("--preview-dir", default=None)
args = ap.parse_args()

eku.set_ensemble_scheme("top3_settings")
eku.set_allow_partial_ensembles(False)
for ext, fig_dir, latest in (("pdf", REPO / "figures" / "2026-11-22_paper_figures", REPO / "figures" / "paper_figures_latest"),
                             ("png", args.preview_dir, None)):
    if fig_dir is None:
        continue
    pf.configure_figures(save=True, fig_dir=Path(fig_dir), ext=ext)
    pf.FIG_DIR_LATEST = Path(latest or fig_dir)  # previews: only the preview dir (configure_figures ignores None)
    for key in args.figs:
        lab, fn = FIGS[key]
        fn()
        eku.report_partial_ensembles(lab)
