#!/usr/bin/env python3
"""Projection effect or posterior bias? Posterior *peak* vs marginal *mean* on the 1000 CV-indiv mocks. (2026-12-08)

At the SHAMe truth, the 1000 CV-indiv full-combo posteriors have marginal means shifted by -0.85 <std> in sigma8*b1
(-0.83 in b1). If that is a projection (prior-volume) effect, the joint posterior still peaks near the truth on
average and only the marginals shift; if the posterior itself is displaced, the peak shifts too.

For each mock: candidates = the saved draws of all K=3 members (subsampled); ensemble density
q(theta|x) = mean_k q_k(theta|x) from each member's flow (estimator.log_prob, network/reparameterized coordinates);
peak = argmax over candidates, then refined by gradient ascent on log q (kept only if it stays in the prior support
and improves log q). Reports, per parameter, <(peak - truth)/std> next to <(mean - truth)/std> (std = each mock's
marginal posterior std), plus the scatter of peaks.
Caveat: the peak is coordinate dependent (here the network's coordinates: sigma8*b1, sigma8*b2, ...).

  sbatch --job-name=cvindiv_map jobs/job_cvindiv_map_check.s [--n-obs 1000] [--n-cand-per-member 2000]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
import compute_paper_quantities as cpq  # noqa: E402  (sets the v2 env vars)
import data_loader  # noqa: E402
import ensemble_kmax_utils as eku  # noqa: E402
import sbi_model  # noqa: E402
import utils_inference  # noqa: E402

FN_LIST = REPO / "code_auxiliary" / "jobs" / "lists" / "cvindiv_top_rand16.txt"
FN_OUT = Path(cpq.os.environ["MUCHISIMOCKS_RESULTS"]) / "paper_checks" / "cvindiv_map_check.npz"
REPORT = ["sigma8_cold_x_b1", "omega_cold", "sigma8_cold", "b1", "b2", "bs2"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-obs", type=int, default=1000)
    p.add_argument("--n-cand-per-member", type=int, default=2000)
    p.add_argument("--chunk", type=int, default=250, help="candidates per log_prob call")
    p.add_argument("--n-steps", type=int, default=300)
    p.add_argument("--threads", type=int, default=8)
    return p.parse_args()


def load_members(n_obs):
    cfg = yaml.safe_load(open(REPO / "code_auxiliary" / FN_LIST.read_text().split()[1]))
    stats, tags_mask = cfg["statistics"], list(cfg["tags_mask"])
    _k, y, *_ = data_loader.load_data("muchisimocks", stats, cfg["tag_params_test"], cfg["tag_biasparams_test"],
                                      tag_noise=cfg.get("tag_noise_test"), tags_mask=tags_mask)
    y = [yi[:n_obs] for yi in y]
    param_names_train = data_loader.get_param_names(tag_params=cfg["tag_params"], tag_biasparams=cfg["tag_biasparams"])
    mask = "".join(tags_mask)
    members = []
    for nth in range(eku.N_ENSEMBLE_K):
        d = eku.model_dir(list(stats), mask, nth)
        net = sbi_model.SBIModel(tag_sbi=d.name[len("sbi"):], run_mode="load", param_names=param_names_train,
                                 statistics=stats)
        net.run()
        x = np.concatenate([net.scalers_y[i].scale(y[i]) for i in range(len(stats))], axis=1).astype(np.float32)
        fn_s = d / f"samples_test{cfg['tag_data_test']}_pred.npy"
        samples = np.load(fn_s, mmap_mode="r")[:, :n_obs, :]
        print(f"member {nth}: {d.name}  x {x.shape}  samples {samples.shape}", flush=True)
        members.append(dict(est=net.posterior.posterior_estimator.eval(), prior=net.posterior.prior,
                            x=torch.as_tensor(x), samples=np.asarray(samples), names=[str(n) for n in net.param_names]))
    names = members[0]["names"]
    assert all(m["names"] == names for m in members)
    return members, names


def log_q_ens(members, theta, grad=False):
    """theta (m, n_obs, d) -> log of the equal-weight mixture density, (m, n_obs)."""
    lps = []
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        for mb in members:
            lps.append(mb["est"].log_prob(theta, condition=mb["x"]))
        return torch.logsumexp(torch.stack(lps), dim=0) - np.log(len(members))


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    members, names = load_members(args.n_obs)
    n_obs, d = members[0]["x"].shape[0], len(names)
    rng = np.random.default_rng(0)

    # Candidates: subsample each member's draws, pool.
    cand = np.concatenate([mb["samples"][rng.choice(mb["samples"].shape[0], args.n_cand_per_member, replace=False)]
                           for mb in members], axis=0)  # (M, n_obs, d)
    ok = np.isfinite(cand).all(-1)
    cand_t = torch.as_tensor(np.nan_to_num(cand), dtype=torch.float32)
    lq = torch.full(cand.shape[:2], -np.inf)
    for i0 in range(0, cand.shape[0], args.chunk):
        lq[i0:i0 + args.chunk] = log_q_ens(members, cand_t[i0:i0 + args.chunk])
        if i0 % (10 * args.chunk) == 0:
            print(f"  log_prob candidates {i0}/{cand.shape[0]}", flush=True)
    lq[~torch.as_tensor(ok)] = -np.inf
    i_best = lq.argmax(0)
    peak0 = cand_t[i_best, torch.arange(n_obs)]  # (n_obs, d)
    lq0 = lq[i_best, torch.arange(n_obs)]

    # Gradient-ascent refinement in per-mock standardized coordinates.
    pooled = np.concatenate([mb["samples"] for mb in members], axis=0)
    sd = torch.as_tensor(np.nanstd(pooled, axis=0), dtype=torch.float32)  # (n_obs, d)
    u = torch.zeros(n_obs, d, requires_grad=True)
    opt = torch.optim.Adam([u], lr=0.02)
    for step in range(args.n_steps):
        opt.zero_grad()
        th = (peak0 + u * sd).unsqueeze(0)
        loss = -log_q_ens(members, th, grad=True).sum()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print(f"  refine step {step}: mean log q {-loss.item() / n_obs:.3f}", flush=True)
    with torch.no_grad():
        peak1 = peak0 + u * sd
        lq1 = log_q_ens(members, peak1.unsqueeze(0))[0]
        in_supp = sbi_model.within_support(members[0]["prior"], peak1.unsqueeze(0)).reshape(-1)
        better = in_supp & (lq1 > lq0)
        peak = torch.where(better[:, None], peak1, peak0)
    print(f"refinement accepted for {int(better.sum())}/{n_obs} mocks; "
          f"median log q gain {float((lq1 - lq0)[better].median()) if better.any() else 0:.3f}", flush=True)

    # Compare in network coordinates (sigma8_cold_x_b1) and physical (b1, ...).
    truth = cpq._true_values_cv_mean()
    truth.update(cpq._true_values_shame_bias("_nbar0.00022", ["b2", "bs2", "bl"]))
    truth["sigma8_cold_x_b1"] = truth["sigma8_cold"] * truth["b1"]
    sub = pooled[rng.choice(pooled.shape[0], min(6000, pooled.shape[0]), replace=False)]
    su, nu = utils_inference.unreparameterize_theta(sub, names)
    nu = [str(n) for n in nu]
    pk_u, nu2 = utils_inference.unreparameterize_theta(peak.numpy()[None], names)
    pk_u, p0_u = pk_u[0], utils_inference.unreparameterize_theta(peak0.numpy()[None], names)[0][0]
    print(f"\n=== 1000 CV-indiv mocks at the SHAMe truth, full combo, K=3 (n_obs={n_obs}) ===")
    print(f"{'param':18s} {'truth':>8s} | {'<mean-truth>/std':>17s} {'<peak-truth>/std':>17s} {'<peak0-truth>/std':>18s}"
          f" | scatter(mean)/<std>  scatter(peak)/<std>")
    out = {}
    for pn in REPORT:
        if pn in names:  # network coordinate
            x, i = sub, names.index(pn)
            pk, p0 = peak.numpy()[:, i], peak0.numpy()[:, i]
        else:
            x, i = su, nu.index(pn)
            pk, p0 = pk_u[:, i], p0_u[:, i]
        mu, s = np.nanmean(x[:, :, i], 0), np.nanstd(x[:, :, i], 0, ddof=1)
        t = truth[pn]
        out[pn] = dict(mean=mu, std=s, peak=pk, peak0=p0)
        print(f"{pn:18s} {t:8.4g} | {np.mean((mu - t) / s):+17.2f} {np.mean((pk - t) / s):+17.2f} "
              f"{np.mean((p0 - t) / s):+18.2f} | {np.std(mu) / s.mean():19.2f}  {np.std(pk) / s.mean():19.2f}")
    FN_OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(FN_OUT, names=np.array(names), peak=peak.numpy(), peak0=peak0.numpy(), lq0=lq0.numpy(),
             lq1=lq1.numpy(), refined=better.numpy(),
             **{f"{k}_{pn}": v for pn, dd in out.items() for k, v in dd.items()})
    print(f"wrote {FN_OUT}")


if __name__ == "__main__":
    main()
