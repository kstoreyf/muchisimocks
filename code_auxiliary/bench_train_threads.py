"""bench_train_threads.py

Time sbi NPE training (MAF, 10 transforms) per (hidden width, batch size, thread count) on CPU.
Synthetic data with the v2 pk+pgm shapes (59 features, 11 params), 32k rows; sbi's
max_num_epochs=1 actually runs 2 epochs, so times are per 2 epochs incl. validation.
Findings 2026-11-16: at batch 32-64, more threads are slower (per-step overhead dominates).
--device cuda (2026-11-28): the same on a GPU (sbi NPE device=), to compare with 1 CPU thread; --nx 112 = P+P_gm+B.
Run via code_auxiliary/jobs/job_bench_threads.s.
"""
import argparse
import time

import numpy as np
import torch
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

ap = argparse.ArgumentParser()
ap.add_argument('--threads', type=int, nargs='+', default=[1, 4])
ap.add_argument('--bs', type=int, nargs='+', default=[64, 256, 1024])
ap.add_argument('--hidden', type=int, nargs='+', default=[256, 128])
ap.add_argument('--device', nargs='+', default=['cpu'], choices=['cpu', 'cuda'])
ap.add_argument('--nx', type=int, default=59)
ap.add_argument('--transforms', type=int, default=10)
args = ap.parse_args()

N, NX, NTH = 32000, args.nx, 11
rng = np.random.default_rng(0)
th = rng.uniform(-1, 1, (N, NTH))
theta = torch.tensor(th, dtype=torch.float32)
x = torch.tensor(rng.normal(size=(N, NX)) + th @ rng.normal(size=(NTH, NX)), dtype=torch.float32)
prior = BoxUniform(-torch.ones(NTH), torch.ones(NTH))

for hidden in args.hidden:
    for bs in args.bs:
        for dev, nt in [(d, t) for d in args.device for t in (args.threads if d == 'cpu' else [1])]:
            torch.set_num_threads(nt)
            torch.manual_seed(0)
            inf = NPE(prior=BoxUniform(-torch.ones(NTH), torch.ones(NTH), device=dev), device=dev,
                      density_estimator=posterior_nn(model='maf', hidden_features=hidden,
                                                     num_transforms=args.transforms))
            inf.append_simulations(theta, x)
            t0 = time.time()
            inf.train(max_num_epochs=1, training_batch_size=bs, learning_rate=3e-5,
                      validation_fraction=0.1, show_train_summary=False)
            dt = time.time() - t0
            print(f'\nRESULT {dev:4s} hidden={hidden:3d} bs={bs:4d} threads={nt:2d}: {dt:6.1f} s (2 epochs, 32k rows)'
                  f' -> ~{dt * 10 / 2 / 60:5.2f} min per full 320k epoch', flush=True)
