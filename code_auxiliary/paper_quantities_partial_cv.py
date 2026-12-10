#!/usr/bin/env python3
"""One-off: compute_paper_quantities.py with in-progress CV-indiv samples allowed (2026-12-08).

The P+P_gm CV-indiv runs (job 8568966) were partway through; their *_pred_inprogress.npy hold all 1000 slots with
NaN for unfinished mocks, and the MeanOfCVs macros skip NaN mocks and record n_ok/n_tot in the comment. Writes a
separate .dat (default /scratch/.../paper_checks/paper_quantities_partialcv.dat) so figures/paper_quantities.dat
is untouched.
  sbatch --job-name=paperquant_partialcv jobs/job_paper_quantities_partial_cv.s
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import compute_paper_quantities as cpq  # noqa: E402

_orig = cpq.load_ensemble_member_samples


def _load_allow_cv_inprogress(*args, test_mode="shame", allow_inprogress=None, **kwargs):
    if test_mode == "cvindiv":
        allow_inprogress = True
    return _orig(*args, test_mode=test_mode, allow_inprogress=allow_inprogress, **kwargs)


cpq.load_ensemble_member_samples = _load_allow_cv_inprogress

if __name__ == "__main__":
    argv = sys.argv[1:] or ["--output", str(Path(cpq.os.environ["MUCHISIMOCKS_RESULTS"]) / "paper_checks"
                                          / "paper_quantities_partialcv.dat")]
    cpq.main(argv)
