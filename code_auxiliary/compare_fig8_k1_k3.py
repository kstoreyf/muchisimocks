"""compare_fig8_k1_k3.py

Fig 8 FoB3 curves (SHAMe nbar0.00022, top3_fresh) with the top network only (K=1) vs the K=3 ensemble,
to judge whether Fig 9 (K=1 now) needs settings 2-3. Prints FoB3 / sqrt(chi2_3 limit) per cut.
Run via sbatch (env_v2.sh sourced, from code/).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import ensemble_kmax_utils as eku  # noqa: E402
import plotter_figs as pf  # noqa: E402

eku.set_ensemble_scheme("top3_fresh")
eku.set_allow_partial_ensembles(False)
ref3 = pf.fob_chi2_sqrt_limit(3)
for sweep_name, fn in (("kB", pf._sweep_bispec_fob3), ("kPgm", pf._sweep_pgm_fob3)):
    for stats, _ in pf.STAT_COMBOS_SCALE:
        res = {}
        for k in (1, 3):
            pf.N_ENSEMBLE_K = k
            xs, ys = fn(stats)
            res[k] = dict(zip(xs, ys / ref3))
        print(f"\n{sweep_name} sweep, {'+'.join(stats)}   kmax: K=1  K=3  ratio")
        for x in sorted(set(res[1]) | set(res[3])):
            a, b = res[1].get(x), res[3].get(x)
            r = f"{a / b:5.2f}" if a and b else "  -  "
            print(f"  {x:.2f}: {a if a is None else f'{a:6.2f}'}  {b if b is None else f'{b:6.2f}'}  {r}")
