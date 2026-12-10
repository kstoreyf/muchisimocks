"""make_cvindiv_kpgm024_rand16.py

Does the CV-indiv b1 pipeline shift at the SHAMe point depend on k_max^{P_gm}? (2026-12-09; see
notes/2026-12-08_paper_quantities_highlights.md, "Robustness on SHAMe".) Per-realization CV test
(`_cvshamev2_p0_n1000`, all 1000 mocks) at kpgm0.24 for P + P_gm and P + P_gm + B, K=3 members each, two ensembles:

  newhp: the fiducial (kpgm0.37-sweep) top-3 settings retrained at kpgm0.24 (`_best-rand16-topkpgm0.37[_nbest{n}]`).
         Same hyperparameters as the fiducial ensemble, so only the cut differs: the clean kpgm test.
  oldhp: the top-3 of the kpgm0.24 sweep itself (`_best-rand16[_nbest{n}]`), i.e. the old fiducial ensemble.

Compare with the kpgm0.37 fiducial CV-indiv runs (make_cvindiv_top_rand16.py). Models exist, so the train entry is
"none". Members whose CV-indiv samples already exist are skipped (oldhp P+P_gm+B top setting, 2026-11).

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_cvindiv_kpgm024_rand16.py
  sbatch --job-name=test_cvindiv_kpgm024 --array=0-<n-1> jobs/job_train_v2.s jobs/lists/cvindiv_kpgm024_rand16.txt
"""
import glob
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fresh_fid_rand16 as mff  # noqa: E402  (sets sys.path / cwd for code/)
import data_loader  # noqa: E402
import generate_config_inference as gci  # noqa: E402
import paths  # noqa: E402

KP, KPGM, KB = 0.37, 0.24, 0.24
COMBOS = {"pk_pgm": ["pk", "pgm"], "pk_pgm_bispec": mff.PPB}
K_TAG = {"pk": data_loader.kcut_tag("pk", KP), "pgm": data_loader.kcut_tag("pgm", KPGM),
         "bispec": data_loader.kcut_tag("bispec", KB)}


def cvindiv_done(fn_config):
    """True if the per-realization CV samples of this test config's model already exist."""
    name = Path(fn_config).name
    tag_model = name[len("config_TRAIN_"):name.index("_TEST_")]
    tag_test = name[name.index("_TEST_") + len("_TEST_"):-len(".yaml")]
    d = Path(paths.DIR_RESULTS) / "results_sbi" / f"sbi_{tag_model}"
    stat = tag_model[len("muchisimocks_"):tag_model.index("_kp")]
    return bool(glob.glob(str(d / f"samples_test_muchisimocks_{stat}_*{tag_test}_pred.npy")))


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    lines, skipped = [], []
    source_tags = dict(gci.SWEEP_SOURCE_TAGS)
    for hp in ("newhp", "oldhp"):
        # oldhp = plain "_best-rand16" names (kpgm0.24 sweep): drop the "-topkpgm0.37" source tag while building
        gci.SWEEP_SOURCE_TAGS = source_tags if hp == "newhp" else {}
        for combo, stats in COMBOS.items():
            for nth in (0, 1, 2):
                fn = gci.generate_test_config_from_preset(
                    "fixed_cosmo_shame_sample", tag_params="_p5_n10000", noise_mode="noisy", overwrite=True,
                    statistics=stats, tags_mask=[K_TAG[s] for s in stats], tag_sweep=mff.TAG_SWEEP,
                    nth_best_run=None if nth == 0 else nth, seed=0)
                assert Path(fn).is_file(), fn
                (skipped if cvindiv_done(fn) else lines).append(f"none {mff.rel(fn)}")
    gci.SWEEP_SOURCE_TAGS = source_tags
    fn_list = mff.DIR_LISTS / "cvindiv_kpgm024_rand16.txt"
    fn_list.write_text("\n".join(lines) + "\n")
    print(f"wrote {fn_list} ({len(lines)} lines); skipped (done): {len(skipped)}")
    print("\n".join(lines + [f"[skip] {s}" for s in skipped]))


if __name__ == "__main__":
    main()
