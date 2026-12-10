# Paper quantities: summary of findings (2026-12-08, checked 12-09)

Short version. Macro names, tables, method details and scripts are in `2026-12-08_paper_quantities_details.md`.

**Source:** `figures/paper_quantities.dat`, job 8568967 (12-08 13:17). v2 fiducial cuts kp0.37 / kpgm0.37 / kb0.24;
K=3 ensembles throughout. The file is complete: 170 macros, no `XX` placeholders, no partial ensembles. Nothing it
depends on has changed since. The last placeholders were the per-mock CV values for P_gg+P_gm (`MeanErrMeanOfCVs*`,
`PrecPctMeanOfCVs*`), filled after the per-mock runs for P, P+B and P+P_gm finished on 12-08.

Notation:
- width = half the 16–84% interval; gain = err_ref/err_new − 1; "full" = P_gg+P_gm+B.
- CV mean = inference on the mean data vector of the 1000 CV mocks (SHAMe cosmology and bias).
- CV per mock = mean over inference on each of the 1000 CV mocks.
- lo / fid / hi = the three SHAMe densities (1.1, 2.2, 5.4 × 10⁻⁴).

Macro names (in `paper_quantities.dat`; use as `\RelErrShameOodFidPkPgmBSigmaEight\%`) are
`<quantity><sample><combo>[Vs<ref combo>]<parameter>`:
- quantity: `RelErr` (%), `PrecPct` (gain in %, written when ≤ 100%), `PrecFactor` (err_ref/err_new, when the gain
  is > 100%), `MeanErr` (mean width), `FoBSigma` (|offset|/σ), `ShiftSigmaMatched`, `FoMIncrPct`, `Err`, `FracDiffPctErr`.
- sample: `CVMean`, `MeanOfCVs` (CV per mock), `ShameOodLo` / `ShameOodFid` / `ShameOodHi`, `MeanOfCoverage`,
  `CVRecentered`.
- combo: `Pk`, `PkPgm`, `PkB`, `PkPgmB` (full).
- parameter: `OmegaC`, `SigmaEight`, `Bo` (b1), `Bt` (b2), `Bs` (bs2), `BL` (b_ℓ).
- Example: `\PrecFactorShameOodFidPkPgmVsPkSigmaEight` = 3.8 (the "×3.8" below); `\PrecPctCVMeanPkPgmBVsPkPgmBo` = 48.
- Watch out: `MeanErrMeanOfCVsPkPgmBo` is P_gg+P_gm b1, and `MeanErrMeanOfCVsPkPgmBBo` is full b1.

## Main results

Precision gains (`PrecFactor<sample><combo>Vs<ref><param>` for ×, `PrecPct...` for %; per mock: `PrecPctMeanOfCVs*`):

| comparison           | sample          | σ8               | b1               | Ω_c            |
|----------------------|-----------------|------------------|------------------|----------------|
| P_gm added to P_gg   | CV mean         | ×3.6             | ×4.3             | +61%           |
|                      | SHAMe lo/fid/hi | ×4.1 / 3.8 / 3.0 | ×4.3 / 4.5 / 4.4 | +63 / 55 / 48% |
| full vs P_gg         | CV mean         | ×4.1             | ×6.4             | +56%           |
|                      | SHAMe lo/fid/hi | ×4.9 / 4.0 / 3.5 | ×6.4 / 5.9 / 5.6 | +61 / 55 / 43% |
| B added to P_gg+P_gm | CV mean         | +13%             | +48%             | −3%            |
|                      | CV per mock     | +17%             | +53%             | −3%            |
|                      | SHAMe lo/fid/hi | +21 / 5 / 14%    | +48 / 30 / 26%   | −1 / 0 / −3%   |

Relative errors (%) (`RelErr<sample><combo><param>`, e.g. `\RelErrShameOodFidPkPgmBOmegaC` = 4.8; lo/hi n̄ also written):

| combo     | sample    | σ8  | b1   | Ω_c |
|-----------|-----------|-----|------|-----|
| P_gg      | CV mean   | 6.6 | 33.2 | 7.6 |
| P_gg+P_gm | CV mean   | 1.8 | 7.7  | 4.8 |
| full      | CV mean   | 1.6 | 5.2  | 4.9 |
| full      | SHAMe fid | 1.6 | 5.4  | 4.8 |

Per-mock widths at the SHAMe point (1000 CV mocks) (`MeanErrMeanOfCVs<combo><param>`):

| combo     | σ8    | b1    | Ω_c   |
|-----------|-------|-------|-------|
| P_gg+P_gm | 0.016 | 0.041 | 0.014 |
| full      | 0.014 | 0.027 | 0.015 |

- **P_gm is the big win:** a 3–4× gain in σ8 and b1 over P_gg alone, and +50–60% in Ω_c.
- **B mostly helps the bias parameters.** On top of P_gg+P_gm it improves b2 ×2.2–2.8 and b_ℓ ×2.2–2.6, and b1 by
  about 50%. It adds nothing on Ω_c, and nothing on bs2 except at lo n̄. The σ8 gain is about 15%; the single SHAMe
  fid mock gives only 5%, which is within network scatter. The per-mock gains match the CV-mean gains, so the CV
  mean is a fair summary.
- **The B gain grows with b1.** On the coverage set, the full-over-P_gg+P_gm gain in σ8 goes from about 8% at
  b1 < 0 to about 37% at b1 > 2 (SHAMe, b1 = 0.47: about 16%). It doesn't depend on cosmology. "The bispectrum matters
  more for more strongly biased tracers."
- **Small scales are worth more with B.** Raising the overall k_max from the EFT cut (0.21) to 0.37 increases the
  σ8 FoM on SHAMe fid by 68% with the full combo, and by 24% with P_gg+P_gm alone
  (`FoMIncrPctShameOodFidPkPgmBSigmaEightKmaxMaxVsKmaxEFT`, `...PkPgmSigmaEight...`).
- **The mean data vector stands in for a typical mock.** Its widths are within 1–7% of the pooled per-mock widths
  (Appendix A; `FracDiffPctErrCVRecenteredVsCVMeanPkPgmB<param>`, `FracDiffPctErrMeanOfCVsVsCVRecenteredPkPgmB<param>`).

## Robustness on SHAMe

- **|offset from truth| on SHAMe, full combo** (`FoBSigmaShameOod{Lo,Fid,Hi}PkPgmB<param>`, unsigned, lo / fid / hi):
  Ω_c 1.3 / 0.9 / 0.4, σ8 0.6 / 0.6 / 0.3, b1 1.2 / 1.3 / 0.9, b2 0.2 / 0.3 / 0.2, bs2 0.2 / 0 / 0, b_ℓ 0.5 / 0.7 / 0.4.
  Ω_c and σ8 are high, opposite to b1 (along the degeneracy). At fid the σ8 part is mostly projection.
- **SHAMe minus phase-matched mock** (`ShiftSigmaMatchedShameOod{Lo,Fid,Hi}PkPgmB<param>`, signed): ≤ 0.3σ at fid and hi
  except b1 (−0.5 / −0.2) and b_ℓ (+0.3 / +0.4). It grows at lo n̄: Ω_c +0.8, σ8 +0.4, b1 −0.8, b2 −0.5.
- **b1 is 1.3σ low** (fid; lo 1.25σ, hi 0.9σ; `FoBSigmaShameOod{Lo,Fid,Hi}PkPgmBBo`). The breakdown, full combo at fid:

  | part                                                      | b1 shift |
  |-----------------------------------------------------------|----------|
  | our pipeline at the SHAMe parameters: projection          | ≈ −0.3σ  |
  | our pipeline at the SHAMe parameters: displaced posterior | ≈ −0.5σ  |
  | model mismatch (SHAMe vs phase-matched mock)              | ≈ −0.5σ  |
  | total on SHAMe                                            | −1.3σ    |

  - The pipeline part comes from the 1000 CV mocks of our own forward model at the SHAMe parameters. The
    phase-matched mock shows the same shift, so it is not cosmic variance.
  - With P_gg+P_gm alone, the pipeline shift is −0.68σ and the mismatch about −0.3σ. So adding B makes both a
    little larger.
  - The offset sits in the well-constrained amplitude σ8·b1, not along a degeneracy.
- **The pipeline shift is not a v2 bug.** The v1 networks show the same pattern on the same CV mocks. The ensemble
  members agree in sign, and the code checks found nothing. Suggested wording: "the ~1.3σ b1 offset on SHAMe is
  largely present when the same pipeline is applied to 1000 mocks of our forward model at the SHAMe parameters
  (−0.8σ); ~0.5σ is attributable to model mismatch."
- **The pipeline shift appears once P_gm reaches k ≈ 0.15, but whether it grows further with k_max^{P_gm} is
  unclear** (`cvindiv_shift_vs_kpgm.py`; b1 offset on the 1000 CV mocks):
  - v1 P+P_gm, one network per cut: −0.017 (−0.3σ) at kpgm0.10, then a plateau around −0.025 (−0.3 to −0.7σ)
    from 0.15 to 0.37.
  - v2 P+P_gm at kpgm0.37: −0.030 (−0.68σ), the same level as v1.
  - v2 full combo: −0.005 (−0.2σ) at kpgm0.24 with a single network, vs −0.010 to −0.038 (−0.56 to −1.15σ) for the
    three kpgm0.37 members. The absolute offset changes, not the width.
  - The kpgm0.37 members differ by up to 4×, and the kpgm0.24 value comes from a single network close to the
    smallest member. So a move of the fiducial from kpgm0.24 to 0.37 making b1 worse is not established. A K=3
    ensemble at kpgm0.24 on the CV mocks would settle it.
- **Fig. 7 makes the offset look like about 1σ** because its contours are 68% of the 2D mass (ChainConsumer
  `sigma2d=False`). Either switch to `sigma2d=True` or say "68/95% 2D" in the caption.

## Calibration and widths at the SHAMe point

Bias in units of the posterior std, and fraction of the 1000 CV mocks with the truth inside their 68% interval
(not macros yet: from `cvindiv_calibration_check.py`):

| combo     | σ8 bias | σ8 in 68% | b1 bias | b1 in 68% | Ω_c bias | Ω_c in 68% |
|-----------|---------|-----------|---------|-----------|----------|------------|
| P_gg      | −1.74   | 0.00      | +0.48   | 0.96      | −0.54    | 0.76       |
| P_gg+B    | −2.25   | 0.00      | +2.01   | 0.00      | −0.11    | 0.92       |
| P_gg+P_gm | +0.68   | 0.74      | −0.68   | 0.83      | +0.16    | 0.84       |
| full      | +0.47   | 0.83      | −0.83   | 0.54      | +0.24    | 0.78       |

- **The headline combos are conservative there.** For P_gg+P_gm and the full combo the truth is inside the 68%
  interval for 74–84% of mocks; the exception is full-combo b1 (54%, because of the shift above).
- **P alone and P+B miss σ8 on every mock,** with almost no mock-to-mock scatter. For P alone σ8·b1 is unbiased, so
  this is a projection along the σ8–b1 degeneracy. Mention it if P or P+B constraints are shown at the SHAMe point.
- **Posteriors at the SHAMe point are 2–4× narrower than at typical coverage points with similar b1.** The likely
  reason is SHAMe's small higher-order biases, which put it in a low-degeneracy corner. So the 1.6% σ8 is not
  typical of the prior volume; say so if quoting it as a headline.

## Cautions

- **Network scatter is large unless ensembled.** Moving from partial to full ensembles changed the B-over-P_gg+P_gm σ8
  gain on the CV mean from 51% to 13%. Seed scatter is about 3–10% in marginal FoM.
- **`MeanOfCoverage*` gains are inflated** because they average noisy ratios: σ8 33% as a mean of ratios vs 21% as a
  ratio of mean widths. Consider switching those macros to the ratio of mean widths or the median. The
  per-mock CV gains (`MeanOfCVs*`) are barely affected (σ8 17% vs 14%).
- **No `PrecFactor*` version of the per-mock CV gains is written,** because none of them exceeds 100%.

## Open

1. **A network-free test of the pipeline shift:** a local regression of the training summaries around the SHAMe
   parameters, compared with the CV mean data vector.
2. **Why the SHAMe point is so narrow:** small test sets at the SHAMe cosmology and b1 that vary b2/bs2/bl, or only
   the noise; or a Fisher forecast at the SHAMe point vs coverage mock #177.
3. **Does the b1 pipeline shift depend on k_max^{P_gm}?** Run per-mock CV inference with a K=3 full-combo ensemble
   at kpgm0.24, and compare it with the kpgm0.37 shift (−0.83σ).
4. **Fig. 7 contour convention** and the `MeanOfCoverage*` metric choice (see Cautions).
