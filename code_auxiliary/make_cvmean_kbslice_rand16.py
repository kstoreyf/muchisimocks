"""make_cvmean_kbslice_rand16.py

CV-mean test (fixed_cosmo_shame_mean: posterior on the mean of the 1000 CV mocks at the SHAMe truth) for the K=3
P + P_gm + B members along the k_max^B slice (kpgm0.37 fixed), for the FoB-vs-k_max^B figure comparing SHAMe,
phase-matched and CV mean (figure variants nb, user 2026-12-09). Members as Fig 8 (eku scheme top3_fresh, including
MEMBER_REPLACEMENTS); the fiducial kb0.24 already has it. Test only (models trained).

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_cvmean_kbslice_rand16.py
  sbatch --job-name=test_cvmean_kbslice --array=0-23 jobs/job_train_v2.s jobs/lists/cvmean_kbslice_rand16.txt
"""
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import generate_config_inference as gci  # noqa: E402
import ensemble_kmax_utils as eku  # noqa: E402
import plotter_figs as pf  # noqa: E402


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    assert gci.SWEEP_MASKS["pgm"] == "_kpgm0.37", "expects the kpgm0.37 fiducial"
    eku.set_ensemble_scheme("top3_fresh")
    kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    lines = []
    for tag_kb in pf.TAGS_KMAX_KB:
        mask = pf._joined_kb_kpgm(tag_kb, pf.FIDUCIAL_MASKS["pgm"])
        for nth in range(eku.N_ENSEMBLE_K):
            if eku.member_samples_path(mff.PPB, mask, nth, test_mode="cvmean").is_file():
                continue
            suffix = eku.member_suffix(nth, mff.PPB, [mask])
            m = re.fullmatch(r"(?:_nbest(\d))?(?:_seed(\d+))?", suffix)
            assert m and int(m.group(1) or 0) == nth, (mask, nth, suffix)
            seed = int(m.group(2) or 0)
            tags_mask = re.findall(r"_k[a-z]+[0-9.]+", mask)
            ln = mff.line(mff.PPB, tags_mask, nth, seed, kw, train=False, ood=False, matched=False, cvmean=True)
            model_name = eku.model_dir(mff.PPB, mask, nth).name[len("sbi_"):]
            assert f"_TRAIN_{model_name}_TEST_" in ln, (model_name, ln)
            lines.append(ln)
    fn = mff.DIR_LISTS / "cvmean_kbslice_rand16.txt"
    fn.write_text("\n".join(lines) + "\n")
    print(f"wrote {fn} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
