"""make_matchedmean_pk_pkb_rand16.py (2026-12-09)

Phase-matched mock mean test (`_shamematched<nbar>_p0_n10` ... `_noisematched`, evaluate_mean) at the 3 SHAMe densities
for the K=3 ensemble members of P and P+B at the fiducial cuts (top, nbest1, nbest2; seed 0). P+P_gm and the full
combo already have them. Skips members whose prediction already exists. One line per member, test-only.

Run with env_v2.sh sourced (seconds; login node is fine):
  python make_matchedmean_pk_pkb_rand16.py
  sbatch --job-name=test_matchedmean_pk_pkb --array=0-<n-1> jobs/job_train_v2.s jobs/lists/matchedmean_pk_pkb_rand16.txt
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIR_CODE = HERE.parent / "code"
sys.path.insert(0, str(DIR_CODE))
os.chdir(DIR_CODE)   # configs are written with paths relative to code/

import generate_config_inference as gci  # noqa: E402

TAG_SWEEP = "-rand16"
COMBOS = [["pk"], ["pk", "bispec"]]
NTHS = [None, 1, 2]
FN_LIST = HERE / "jobs" / "lists" / "matchedmean_pk_pkb_rand16.txt"


def main():
    assert os.environ.get("MUCHISIMOCKS_DATA", "").endswith("data_v2"), "source code_auxiliary/env_v2.sh first"
    train_kw = gci.resolve_train_tag_bundle("_p5_n10000", "noisy")
    lines = []
    for statistics in COMBOS:
        tags_mask = [gci.SWEEP_MASKS[s] for s in statistics]
        for nth in NTHS:
            tests = []
            for nbar_tag in gci.NBAR_TAGS_SHAME:
                nbar = nbar_tag[len("_nbar"):]
                fn = gci.generate_test_config(
                    overwrite=True, statistics=statistics, tags_mask=tags_mask, tag_sweep=TAG_SWEEP,
                    nth_best_run=nth, seed=0, **train_kw, evaluate_mean=True,
                    tag_params_test=f"_shamematched{nbar}_p0_n10",
                    tag_biasparams_test=f"_biasshame{nbar}_noisebest_p0_n1",
                    tag_noise_test="_noisematched")
                assert Path(fn).is_file(), fn
                name = Path(fn).stem[len("config_TRAIN_"):]
                tag_train, tag_test = name.split("_TEST_")
                tests.append((os.path.relpath(fn, DIR_CODE), tag_train, tag_test))
            todo = []
            for rel, tag_train, tag_test in tests:
                hits = list(Path("/scratch/kstoreyf/muchisimocks/results_v2/results_sbi").glob(
                    f"sbi_{tag_train}/samples_test_*{tag_test}_pred.npy"))
                print(("have " if hits else "TODO ") + tag_train[-40:] + " | " + tag_test[:30])
                if not hits:
                    todo.append(rel)
            if todo:
                lines.append(" ".join(["none"] + todo))
    FN_LIST.write_text("\n".join(lines) + "\n")
    print(f"wrote {FN_LIST} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
