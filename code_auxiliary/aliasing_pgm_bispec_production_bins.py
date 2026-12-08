"""P_gm and B of the deposit-aliasing test fields, measured exactly as in production.

Companion to aliasing_pk_production_bins.py (P(k)). Uses the k-cut, deconvolved operator fields saved
by code/test_deposit_aliasing.py (bias_fields_<cfg>.npy) and production's estimators:
  - P_gm: compute_statistics.compute_pgm, tracer x matter, matter = the "1" operator / 512^3 (v2),
    32 log bins 0.01-0.4 h/Mpc.
  - B: compute_statistics.compute_bispectrum (PolyBin3D, 12 linear bins 0.01-0.4, b0).
Also stores the Gaussian errors of one box for the reference (deposit 1024^3) fields:
  - P_gm: sigma^2 = (P_gm^2 + P_gg P_mm) / N_modes (noiseless P_gg, as for the P(k) band).
  - B: diag of the inverse ideal PolyBin Fisher matrix with P_fid = the reference tracer P(k)
    (same as select_shame_noisebest.gaussian_var_B, here on the 1000/128 production grid).

Output: <DIR_DATA>/aliasing_test/LH0/pgm_bispec_production_bins.npz
    sbatch --job-name=alias_pgm_bispec jobs/job_aliasing_pgm_bispec_production_bins.s   (from code_auxiliary/)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import compute_statistics  # noqa: E402
import paths  # noqa: E402
import test_deposit_aliasing as tda  # noqa: E402
import utils_model  # noqa: E402

CFGS = ["ng256", "ng512", "ng1024"]
REF = "ng1024"
N_GRID_ORIG = 512  # particle grid; production normalises tracer and matter by this
N_GRID = 128
L_BOX = 1000.0
TAG_BIAS = "_nbar0.00022"
K_EDGES_B = np.linspace(0.01, 0.4, 13)  # compute_statistics.compute_bispectrum defaults


def make_bspec(Pk=None):
    import PolyBin3D as pb
    base = pb.PolyBin3D([L_BOX] * 3, N_GRID, Pk=Pk, backend="fftw", nthreads=tda.N_THREADS, sightline="global")
    return pb.BSpec(base, K_EDGES_B, applySinv=None, mask=None, lmax=1,
                    k_bins_squeeze=K_EDGES_B.copy(), include_partial_triangles=False)


def numpy_pk(field):
    """P(k) of the field exactly as passed to PolyBin (same units), bins of width k_f."""
    kf = 2 * np.pi / L_BOX
    kx = np.fft.fftfreq(N_GRID, d=1. / N_GRID) * kf
    kz = np.fft.rfftfreq(N_GRID, d=1. / N_GRID) * kf
    kmag = np.sqrt(kx[:, None, None]**2 + kx[None, :, None]**2 + kz[None, None, :]**2)
    edges = np.arange(0.5, N_GRID // 2) * kf
    idx = np.digitize(kmag.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    w = np.full(kmag.shape, 2.0); w[..., 0] = 1; w[..., -1] = 1
    w = w.ravel()[ok]
    fk = np.fft.rfftn(field - field.mean()) * (L_BOX / N_GRID)**3
    p = (np.abs(fk)**2).ravel()[ok] * w
    nb = len(edges) - 1
    return 0.5 * (edges[1:] + edges[:-1]), np.bincount(idx[ok], p, nb) / np.bincount(idx[ok], w, nb) / L_BOX**3


def main():
    dir_alias = paths.DIR_DATA / "aliasing_test" / "LH0"
    param_dict = tda.load_param_dict(tda.DIR_RERUN, 0)
    cosmo = utils_model.get_cosmo(param_dict, a_scale=1.0, sim_name="quijote")
    bias = utils_model.bias_dict_shame[TAG_BIAS]
    bias_vector = [bias[n] for n in utils_model.biasparam_names_ordered]
    base_bispec = compute_statistics.setup_bispec(L_BOX, N_GRID, tda.N_THREADS)

    out = {}
    for c in CFGS:
        fields = np.load(dir_alias / f"bias_fields_{c}.npy")
        tracer = np.ascontiguousarray(utils_model.get_tracer_field(fields, bias_vector, N_GRID_ORIG), dtype=np.float32)
        matter = np.ascontiguousarray(fields[0] / N_GRID_ORIG**3, dtype=np.float32)
        pgm = compute_statistics.compute_pgm(tracer, matter, cosmo, L_BOX, n_threads=tda.N_THREADS)
        out["k_pgm"] = np.asarray(pgm["k"])
        out[f"pgm_{c}"] = np.asarray(pgm["pk"])
        bspec, bk = compute_statistics.compute_bispectrum(base_bispec, tracer.astype(np.float64))
        out["k123"] = bspec.get_ks()
        out[f"bk_{c}"] = np.asarray(bk["b0"])
        if c == REF:
            pk_tr = compute_statistics.compute_pk(tracer, cosmo, L_BOX, n_threads=tda.N_THREADS)
            pk_m = compute_statistics.compute_pk(matter, cosmo, L_BOX, n_threads=tda.N_THREADS)
            assert np.allclose(pk_tr["k"], pgm["k"])
            kf = 2 * np.pi / L_BOX
            edges = np.logspace(np.log10(0.01), np.log10(0.4), 33)
            n_modes = 4 * np.pi / 3 * (edges[1:]**3 - edges[:-1]**3) / kf**3
            p_gm = np.asarray(pgm["pk"])
            out["sigma_frac_pgm"] = np.sqrt((p_gm**2 + np.asarray(pk_tr["pk"]) * np.asarray(pk_m["pk"])) / n_modes) / np.abs(p_gm)
            k_np, p_np = numpy_pk(tracer.astype(np.float64))
            kk = np.concatenate([[0.], k_np, [10.]])
            pp = np.concatenate([[p_np[0]], p_np, [p_np[-1]]])
            F = make_bspec(Pk=[kk, pp]).compute_fisher_ideal(discreteness_correction=True)
            out["sigma_frac_bk"] = np.sqrt(np.diag(np.linalg.inv(F))) / np.abs(out[f"bk_{c}"])
        print(c, "done", flush=True)
    out["bias_tag"] = TAG_BIAS
    np.savez(dir_alias / "pgm_bispec_production_bins.npz", **out)
    print("saved", dir_alias / "pgm_bispec_production_bins.npz")


if __name__ == "__main__":
    main()
