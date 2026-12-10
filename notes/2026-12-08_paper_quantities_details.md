# Paper quantities: details and checks (2026-12-08)

Full record behind `2026-12-08_paper_quantities_highlights.md` (the short summary). Macro names are given so
numbers can be traced to `figures/paper_quantities.dat`.

Source: `figures/paper_quantities.dat` from job 8568967 (2026-12-08 13:17; `code/compute_paper_quantities.py`, v2, fiducial cuts
kp0.37 / kb0.24 / kpgm0.37). Posterior numbers use the K=3 `top3_settings` ensemble with no partial ensembles. The
FoM-vs-k_max numbers use the K=3 `top3_fresh` ensemble (`FOM_KMAX_K_MEMBERS` = `N_ENSEMBLE_K` since 12-08).
The previous file (11-24, partial ensembles) is backed up at `/scratch/kstoreyf/muchisimocks/paper_quantities_2026-11-24.dat.bak`.

Notation:
- Width = `0.5*(p84-p16)` of the physical parameter (inner 68% interval).
- "Gain" = `100*(err_ref/err_new - 1)`; `PrecFactor*` = `err_ref/err_new` when the gain is >100%.
- "Full" = P_gg+P_gm+B. CV mean = inference on the mean of the 1000 CV mocks (SHAMe cosmology and bias).

Status: 170 macros, 0 `XX` placeholders, 0 partial ensembles. Checked 2026-12-09: no input or code change since
(later `plotter_figs.py` edits touch only contour figures). The per-mock CV runs for P, P+B and P+P_gm (job 8568966)
filled the last 9 macros:
- `MeanErrMeanOfCVsPkPgm{OmegaC,SigmaEight,Bo}` = 0.014 / 0.016 / 0.041.
- `PrecPctMeanOfCVsPkPgmBVsPkPgm{OmegaC,SigmaEight,Bo}` = −3 / 17 / 53 (per-mock scatter of the gain: σ8 14.7%,
  b1 21.2%).

## Abstract candidates

1. **P_gm is the big win over P_gg alone.**
   - σ8: ×3.6 on the CV mean (`PrecFactorCVMeanPkPgmVsPkSigmaEight`); ×3.0–4.1 on SHAMe lo/fid/hi
     (`PrecFactorShameOod{Lo,Fid,Hi}PkPgmVsPkSigmaEight` = 4.1 / 3.8 / 3.0).
   - b1: ×4.3–4.5 (`PrecFactorCVMeanPkPgmVsPkBo` 4.3; `PrecFactorShameOod*PkPgmVsPkBo` 4.3 / 4.5 / 4.4).
   - Ω_c: +48–63% (`PrecPctCVMeanPkPgmVsPkOmegaC` 61; `PrecPctShameOod*PkPgmVsPkOmegaC` 63 / 55 / 48).
   - σ8 relative error drops from 6.6% (`RelErrCVMeanPkSigmaEight`) to 1.8% (`RelErrCVMeanPkPgmSigmaEight`), and
     to 1.6% for the full combo (`RelErrCVMeanPkPgmBSigmaEight`, `RelErrShameOodFidPkPgmBSigmaEight`).
      **Caveat:** see "Posterior widths at the SHAMe point" below; this is not typical of the prior volume.
2. **Full combo vs P_gg alone:**
   - σ8 ×4.1 (`PrecFactorCVMeanPkPgmBVsPkSigmaEight`; SHAMe `PrecFactorShameOod*PkPgmBVsPkSigmaEight` 4.9 / 4.0 / 3.5).
   - b1 ×6.4 (`PrecFactorCVMeanPkPgmBVsPkBo`; SHAMe 6.4 / 5.9 / 5.6).
   - Ω_c +56% (`PrecPctCVMeanPkPgmBVsPkOmegaC`).
   - Relative errors on SHAMe fid: Ω_c 4.8% (`RelErrShameOodFidPkPgmBOmegaC`), b1 5.4% (`RelErrShameOodFidPkPgmBBo`).
3. **SHAMe OOD robustness:**
   - b2 and bs2 are recovered within ≤0.3σ (`FoBSigmaShameOod*PkPgmBBt` 0.2 / 0.3 / 0.2; `...BBs` 0.2 / 0 / 0).
   - Added 12-09 (job 8605733): `FoBSigmaShameOod*PkPgmB{OmegaC,SigmaEight,BL}` = Ω_c 1.3 / 0.9 / 0.4,
     σ8 0.6 / 0.6 / 0.3, b_ℓ 0.5 / 0.7 / 0.4 (lo / fid / hi; unsigned). Signed values from `shame_b1_offset_check.py`:
     Ω_c +1.29 / +0.90 / +0.43, σ8 +0.58 / +0.56 / +0.34.
   - The SHAMe-minus-matched shift is ≤0.3σ at fid and hi except b1 and b_ℓ (`ShiftSigmaMatchedShameOod{Fid,Hi}PkPgmB*`;
     now also for Bt/Bs/BL: b2 −0.5 / −0.1 / 0, bs2 0 / 0 / 0, b_ℓ +0.2 / +0.3 / +0.4).
   - b1 is the exception; see below.

## Secondary results

- **What B adds on top of P_gg+P_gm: mostly bias.**
  - b2 ×2.2–2.8 (`PrecFactor{CVMean,ShameOod*}PkPgmBVsPkPgmBt`).
  - b_ℓ ×2.2–2.6 (`...BL`).
  - b1 +26–48% (`PrecPct{CVMean,ShameOod*}PkPgmBVsPkPgmBo`: CV mean 48; SHAMe 48 / 30 / 26).
- **k_max interplay (Fig. 9).** FoM(σ8) on SHAMe fid, overall k_max from the EFT cut (0.21) to 0.37:
  - full combo +68% (`FoMIncrPctShameOodFidPkPgmBSigmaEightKmaxMaxVsKmaxEFT`);
  - P_gg+P_gm only +24% (`FoMIncrPctShameOodFidPkPgmSigmaEightKmaxMaxVsKmaxEFT`).
  - B is capped at 0.24 in both, so the extra small-scale P modes are worth more when B is there to break degeneracies.
- **The B gain grows with b1 (coverage set).** Median gain of full over P_gg+P_gm, binned by true b1:

  | true b1                | σ8   | b1   |
  |------------------------|------|------|
  | −1 to 0                | 8–9% | 3–9% |
  | 0.40–0.55 (SHAMe 0.47) | 16%  | 18%  |
  | 1–1.5                  | 35%  | 40%  |
  | 2–3                    | 37%  | 54%  |

  It does not depend on cosmology: coverage mocks nearest SHAMe in (Ω_c, σ8) give the same gain as the full set.
  This explains why `PrecPctMeanOfCoveragePkPgmBVsPkPgmSigmaEight` (33) and `...Bo` (40) are much larger than the
  SHAMe/CV-mean values: half the b1 prior [−1, 3] is above 1. So "the bispectrum matters more for more strongly
  biased tracers."
- **Appendix A, CV width consistency (full combo).**
  - Mean data vector vs recentered pooled posteriors: −1% / +4% / +7% for Ω_c / σ8 / b1
    (`FracDiffPctErrCVRecenteredVsCVMeanPkPgmB{OmegaC,SigmaEight,Bo}`).
  - Mean per-mock width vs recentered: ≤1% (`FracDiffPctErrMeanOfCVsVsCVRecenteredPkPgmB*`).
  - This justifies using the mean data vector as a stand-in for a typical mock.
- **P_gg+B vs P_gg:** b1 +52–61% except lo n̄ +25 (`PrecPct{CVMean,ShameOod*}PkBVsPkBo` = 61 / 25 / 52 / 59), σ8 +15–23% (`...SigmaEight`), and nothing
  on Ω_c (`...OmegaC` 6 / −7 / 0 / 0).

## Nulls and cautions

- **B adds nothing on Ω_c once P_gm is in.** `PrecPct{CVMean,ShameOod*}PkPgmBVsPkPgmOmegaC` is −3 to 0;
  `PrecPctMeanOfCoveragePkPgmBVsPkPgmOmegaC` is 1. This is within network scatter, so call it "no gain".
- **B adds nothing on bs2 at the SHAMe point.** `PrecPct{CVMean,ShameOodFid,ShameOodHi}PkPgmBVsPkPgmBs` = 1 / −3 / 3;
  only lo n̄ shows a gain (33). The 11-24 single-network values (31–59%) were not robust.
- **Partial vs full ensembles.** With full ensembles, `PrecPctCVMeanPkPgmBVsPkPgmSigmaEight` dropped from 51 to 13.
  Differences of tens of percent between combos can be network noise unless ensembled. Seed scatter is roughly
  3–10% in marginal FoM.
- **SHAMe-vs-matched shifts grow at low n̄.** `ShiftSigmaMatchedShameOodLoPkPgmBOmegaC` 0.8 and `...Bo` −0.8, vs
  ≤0.3 at hi.
- **The `MeanOf*` gains average noisy ratios, which biases them up.** This affects `PrecPct/PrecFactorMeanOfCoverage*`,
  `...MeanOfCoverageCenter*` and `...MeanOfCVs*`. On the coverage set the σ8 gain is 32.9% as a mean of ratios,
  21.2% as a median, and 21.0% as a ratio of mean widths (b1: 39.7 / 21.4 / 30.8). Consider switching to the ratio
  of mean widths or the median. For `MeanOfCVs` (a single parameter point) the bias is small: σ8 17 as a mean
  of ratios vs 14 as a ratio of mean widths (0.016/0.014); b1 53 vs 52. `MeanErr*` macros are plain means and are
  unaffected.

## SHAMe b1 offset (`FoBSigmaShameOod*PkPgmBBo` = 1.2 / 1.3 / 0.9)

Full combo, K=3, SHAMe fid: truth 0.4741; posterior 0.437 ± 0.029 (std); median 0.443; 68% interval
[0.412, 0.463]. The truth lies above p84.

Offset definitions:

| n̄   | z_mean (= macro) | z_median (half-width units) | z_tail (mass beyond truth) |
|-----|------------------|-----------------------------|----------------------------|
| lo  | −1.25            | −1.23                       | −1.45                      |
| fid | −1.28            | −1.23                       | −1.70                      |
| hi  | −0.93            | −0.83                       | −1.08                      |

The posterior is skewed toward low b1, so on the truth side it is narrower than the std; the macro does not
overstate the offset. The top network alone gives the same values. P_gg+P_gm alone: −1.00 / −0.91 / −0.57, so
B pulls b1 further.

**σ8·b1** (the parameter the networks sample, `sigma8_cold_x_b1`; truth fid 0.3868) has the same offset as b1:

|                      | lo    | fid   | hi    |
|----------------------|-------|-------|-------|
| SHAMe, z_mean        | −1.25 | −1.35 | −0.97 |
| SHAMe, z_tail at fid |       | −1.81 |       |
| matched, z_mean      | −0.47 | −0.81 | −0.82 |

So the offset is in the well-constrained amplitude itself, not a projection along the b1–σ8 degeneracy.

**Paper macros (12-09, job 8607162):** `FoBSigmaMeanOfCVs<combo><param>` = |⟨mean⟩ − truth| / ⟨std⟩ over the 1000 CV
mocks, all combos and all 6 params (full: Ω_c 0.2, σ8 0.5, b1 0.8, b2 0.5, bs2 0.1, b_ℓ 0.5; P: σ8 1.7; P+B: σ8 2.3, b1 2).
In absolute units the b1 shift is about the same for P+P_gm and full (−0.68 × 0.041 ≈ −0.028 vs −0.83 × 0.027 ≈ −0.022);
it grows in σ units because the posterior narrows.

**Pipeline shift at the SHAMe point (projection or amortization).** Estimated from the 1000 CV mocks: our own
forward model at the SHAMe truth (cosmology, bias, noisebest noise), with different ICs. The shift is
(mean of the 1000 posterior means − truth) / (mean posterior std):

|                    | b1    | σ8·b1 | σ8    | b2    | Ω_c   |
|--------------------|-------|-------|-------|-------|-------|
| mean-based shift   | −0.83 | −0.85 | +0.47 | +0.52 | +0.24 |
| median-based shift | −0.72 | −0.75 |       |       |       |
| truth inside 68%   | 54%   | 50%   |       |       |       |

- **Other combos, K=3** (rerun 18:43, job 8589500), as mean-based / median-based shift:
  - P+P_gm: b1 −0.68 / −0.49; σ8·b1 −0.63 / −0.45.
  - P: b1 +0.48; σ8·b1 +0.03.
  - P+B: b1 +2.01; σ8·b1 +1.84.
  - The P+P_gm pipeline shift (−0.68σ b1) is close to its matched-mock offset (−0.60σ), and to the SHAMe offset
    of −0.91σ minus about 0.3σ of mismatch. So adding B moves the pipeline shift from −0.68σ to −0.83σ, and the
    mismatch from about −0.3σ to about −0.5σ.
- Averaging over ICs removes cosmic variance, so this is systematic.
- The means scatter only 0.35× (b1) to 0.38× (σ8·b1) the posterior width.
- The matched mock's offset (−0.77σ b1, −0.81σ σ8·b1) matches this shift. **It is not IC luck; that earlier claim
  was wrong.**
- This shift is the total pipeline bias at this point. It could be prior volume from marginalizing over b2/bs2/bl
  and noise, or network amortization error; this test cannot separate the two.
- Coverage mocks "nearest" SHAMe show no such shift (b1 +0.29 ± 0.09 for the nearest 100). But no coverage mock is
  close in the higher-order bias parameters.

**Projection vs a displaced posterior: peak test** (`code_auxiliary/cvindiv_map_check.py`, job 8569239).
- **Method:** for each of the 1000 CV-indiv mocks, find the peak of the full K=3 ensemble posterior, using
  `estimator.log_prob` on pooled member draws plus gradient-ascent refinement (accepted for 925/1000). Compare it
  with the 1D marginal mean.
- **Results** (shift in units of each mock's posterior std):

  |       | mean shift | peak shift | reading                                       |
  |-------|------------|------------|-----------------------------------------------|
  | σ8·b1 | −0.86      | −0.74      | ~15% projection; mostly a displaced posterior |
  | b1    | −0.83      | −0.56      | ~1/3 projection, through σ8                   |
  | σ8    | +0.45      | −0.22      | projection                                    |
  | b2    | +0.52      | −0.08      | projection                                    |
  | Ω_c   | +0.21      | +0.34      | no projection                                 |
  | bs2   | −0.13      | −0.85      | peak unreliable (barely constrained)          |

- **Interpretation:** the σ8 and b2 shifts at the SHAMe point are projection effects. The σ8·b1 amplitude itself is
  displaced ~0.75σ low for our own forward model. That is either network bias at this point or a real feature of
  the posterior; to separate them, compare the individual members' peaks.
- **Caveat:** the peak is found in the network coordinates (σ8·b1, σ8·b2, ...), so it is coordinate dependent.

**Breakdown at fid:** total −1.28σ ≈ −0.8σ pipeline shift (≈ −0.3σ projection + ≈ −0.5σ displaced posterior)
+ −0.5σ model mismatch
(`ShiftSigmaMatchedShameOodFidPkPgmBBo`). Suggested wording: "the ~1.3σ b1 offset on SHAMe is largely present
when the same pipeline is applied to 1000 mocks of our forward model at the SHAMe parameters (−0.8σ); ~0.5σ is
attributable to model mismatch." Ω_c is +1.29σ on SHAMe at lo n̄ (matched +0.55): opposite direction to b1, along
their degeneracy.

**Why Fig. 7 makes it look like ~1σ:**
- ChainConsumer 1.1.2 `sigma2d=False` (the default kept in `plot_contours_inf`): the inner contour holds 68% of the
  2D mass. For a Gaussian it extends ±1.52σ in each parameter.
- The b1 offset runs along the Ω_c/σ8 degeneracy (Ω_c +0.9σ, σ8 +0.56σ), so the 2D distance is smaller than 1.28.
- `smooth=4` widens the contours.
- All three n̄ are overlaid (hi n̄ is −0.93σ).
- Use `sigma2d=True` for marginal-1σ contours, or state "68/95% 2D" in the caption.

Non-Gaussian posteriors: the inner 68% interval (equal-tailed 16–84%) is the standard, allowed choice. Report
offsets consistently with it, e.g. the truth's position relative to p16/p84, or the tail-mass equivalent σ, rather
than |mean − truth|/std.

## Posterior widths at the SHAMe point vs the coverage set (open)

At the SHAMe parameters, posteriors are 2–4× narrower than coverage mocks with similar b1. This holds for the CV
mean, SHAMe, the matched mock, and the 1000 individual CV mocks (full combo: σ8 0.014, b1 0.027; P_gg+P_gm:
σ8 0.016, b1 0.041).

| sample                                         | full σ8 | full b1 | P+P_gm σ8 | P+P_gm b1 |
|------------------------------------------------|---------|---------|-----------|-----------|
| coverage, b1 0.40–0.55 (median)                | 0.032   | 0.106   | 0.037     | 0.13      |
| quadratic fit in all 14 params, at SHAMe point | 0.021   | 0.058   | 0.027     | 0.082     |
| coverage, b1 0.25–0.75 (n=125)                 | 0.031   | 0.106   |           |           |
| + small b2/bs2 (n=14)                          | 0.022   | 0.081   |           |           |
| + small bl (n=6)                               | 0.020   | 0.058   |           |           |
| closest single coverage mock #177 (b1 0.478)   | 0.020   | 0.061   |           |           |
| SHAMe point (1000 CV-indiv, mean w68)          | 0.014   | 0.027   | 0.016     | 0.041     |

The quadratic fit gets Ω_c right. SHAMe's small higher-order biases plausibly explain most of the gap: it sits in
a low-degeneracy corner.

**Calibration at the SHAMe point (1000 individual CV mocks, full combo).** The scatter of the posterior means is
0.79 / 0.48 / 0.35 / 0.44 / 0.25 × the mean width for Ω_c / σ8 / b1 / b2 / bs2. Truth inside 68%: 0.78 / 0.83 /
0.54 / 0.84 / 1.00. So the narrow widths are **conservative, not overconfident**, and the σ8 headline is safe on
that front. The coverage set is calibrated overall (std of z ≈ 1).

**Signed offset from truth on SHAMe itself, all combos** (`code_auxiliary/shame_offset_allparams.py`, job 8606134;
(mean − truth)/std, K=3, lo / fid / hi n̄; the full-combo row matches the `FoBSigma*` macros):

| combo  | Ω_c               | σ8                      | b1                      | b2                | bs2               | b_ℓ               |
|--------|-------------------|-------------------------|-------------------------|-------------------|-------------------|-------------------|
| P      | +0.10/−0.08/−0.51 | **−1.47/−1.80/−2.15**   | +0.45/+0.49/+0.54       | −0.48/−0.61/−0.73 | +0.34/+0.32/+0.22 | +0.01/+0.04/+0.49 |
| P+B    | +0.65/+0.23/−0.23 | **−1.77/−2.33/−2.53**   | **+1.72/+1.93/+1.94**   | +0.37/+0.29/+0.19 | −0.13/+0.42/+0.45 | −0.46/+0.12/+0.85 |
| P+P_gm | +1.05/+0.60/+0.38 | +0.81/+0.68/+0.55       | −1.00/−0.91/−0.57       | −0.63/−0.40/−0.23 | +0.27/+0.07/+0.24 | −0.28/−0.16/−0.03 |
| full   | +1.29/+0.90/+0.43 | +0.58/+0.56/+0.34       | −1.25/−1.28/−0.93       | −0.17/+0.32/+0.16 | −0.23/−0.04/−0.05 | +0.50/+0.70/+0.40 |

P alone: σ8 is 1.5–2.2σ low on SHAMe, and the CV-indiv test below gives −1.74σ at fid for our own forward model, so
it is a pipeline projection along the σ8–b1 degeneracy (σ8·b1 is unbiased, +0.01σ), not SHAMe mismatch.

**All combos at the SHAMe point** (rerun 18:42, `cvindiv_calibration_check.py`, job 8589499; K=3, 1000 mocks).
Each cell is bias in ⟨std⟩ / fraction of mocks with the truth inside their 68% interval:

| combo  | Ω_c          | σ8               | b1               | b2           | bs2          |
|--------|--------------|------------------|------------------|--------------|--------------|
| P      | −0.54 / 0.76 | **−1.74 / 0.00** | +0.48 / 0.96     | −0.67 / 0.99 | +0.32 / 1.00 |
| P+B    | −0.11 / 0.92 | **−2.25 / 0.00** | **+2.01 / 0.00** | +0.47 / 0.90 | +0.39 / 0.99 |
| P+P_gm | +0.16 / 0.84 | +0.68 / 0.74     | −0.68 / 0.83     | −0.28 / 0.99 | −0.02 / 0.99 |
| full   | +0.24 / 0.78 | +0.47 / 0.83     | −0.83 / 0.54     | +0.52 / 0.84 | −0.11 / 1.00 |

- **P and P+B miss σ8 on every mock.** The posterior means barely move between mocks: scatter/⟨std⟩ is 0.06
  for P σ8 and 0.08 for P+B σ8. So every mock gives the same answer, about 1.7–2.3σ below the truth. For P+B, b1 is
  also +2σ high, in the opposite direction along the σ8–b1 degeneracy, while σ8·b1 is +1.84σ. For P alone,
  σ8·b1 is unbiased (+0.03σ) and only the split between σ8 and b1 is off. That is the classic projection effect
  for an unconstrained degeneracy.
- **The headline combos are fine.** P+P_gm has the truth inside the 68% interval for 74–84% of mocks, and the
  full combo for 78–84%, except b1 in the full combo (54%).
- **Caveat for the P-only and P+B macros.** Their CV-mean and SHAMe widths are honest, but their σ8 posteriors are
  displaced. This should be mentioned if P-alone or P+B constraints are shown at the SHAMe point (for example in
  Fig. 7).

Possible follow-ups:
1. A small test set at the SHAMe cosmology and b1, varying b2/bs2/bl.
2. The same, varying only the noise parameters.
3. A Fisher forecast at the SHAMe point vs mock #177.

## Audit of the CV-indiv pipeline shift (2026-12-08)

Question: on the 1000 CV-indiv mocks (our forward model at the SHAMe truth), why do posterior means sit off the
truth, and is it a bug? Shift = ⟨(mean − truth)/std⟩ over mocks.

**It's not unlucky or overconfident training.**
- The three ensemble members of each combo always agree in sign. Their spread is ≤ 0.6σ (full combo: −0.56 to −1.15) (`cvindiv_shift_per_network.py`).
- Scatter of the means is 0.25–0.6 × the width, so posteriors are conservative.
- The shift depends on the statistics: P σ8 −1.75; P+B b1σ8 +1.5 to +2.3 and σ8 −2.0 to −2.7; P+P_gm b1σ8 −0.5
  to −0.9; full −0.6 to −1.1 (old kpgm0.24 full: −0.41).

**The shift was already in v1.** The same per-mock test on the v1 networks (`cvindiv_shift_v1.py`; v1 has
per-mock outputs on the same 1000-mock CV set) gives:

| v1 combo          | b1σ8          | σ8           | frac68(σ8) |
|-------------------|---------------|--------------|------------|
| P (kp0.35)        | −0.02         | −1.5         | 0.01       |
| P+B (kb0.25)      | +1.5 to +1.7  | −1.8 to −2.0 | 0.00       |
| P+P_gm (kpgm0.25) | −0.35 to −0.6 | +0.1 to +0.6 | 0.8        |
| full (kpgm0.25)   | −0.4 to +0.1  | +0.3 to +0.7 | 0.7–0.8    |

So the pattern is the same as v2. v1 had a different noise model, narrower priors, and separate code paths, which
makes a v2-specific bug unlikely. v1 was mostly judged on the CV *mean*, which is probably why we didn't notice.
The full combo's b1σ8 shift is larger in v2 (−0.9 vs −0.4). The old v2 kpgm0.24 network gave −0.41, the same as
v1.

**Dependence on kpgm** (`cvindiv_shift_vs_kpgm.py`; absolute b1 offset ⟨mean⟩ − truth, mean std, offset/std):
- v1 P+P_gm (kp0.35, one network per cut):
  - kpgm0.1: −0.017 (std 0.055, −0.30σ).
  - kpgm0.15–0.37: −0.013 to −0.037, scattering around −0.025 (−0.3 to −0.7σ). Std 0.037–0.055.
  - So the offset turns on between kpgm 0.1 and 0.15, then plateaus. The rest is network-to-network noise.
- v2 full combo:
  - kpgm0.24, single network: −0.005 (std 0.023, −0.20σ).
  - kpgm0.37, three members: −0.028 / −0.038 / −0.010 (std 0.029 / 0.033 / 0.018, −0.94 / −1.15 / −0.56σ).
  - The jump comes from a bigger absolute offset, not narrower posteriors (the kpgm0.37 widths are not smaller).
  - But members at one cut differ by up to 4× in absolute offset. The kpgm0.24 point is a single network that
    sits near the lowest kpgm0.37 member, so the trend isn't established.
- v2 P+P_gm kpgm0.37 (partial): −0.024 to −0.038, the same level as v1 at kpgm ≥ 0.25. With the full K=3 ensemble
  (job 8589500) it is −0.030 (std 0.044, −0.68σ).

**Code checks (no bug found).**
- Truth files agree.
- The CV ICs are Gaussian.
- The tracer fields are built the same way (named dicts).
- The bispectrum binning and format are identical.
- All training, coverage and CV statistics were computed after the last relevant code change (11-15 to 11-17).
  The only commits in between are the bias_dict_shame ÷2 and a SEED_BASE_IC key rename.

**Coverage mocks near the SHAMe point** (`coverage_shift_near_shame.py`; per member, full-1000 coverage files):

| combo       | coverage, linear fit in all 14 params, at SHAMe | coverage, nearest 30–100 | CV-indiv     |
|-------------|-------------------------------------------------|--------------------------|--------------|
| P σ8        | −0.55                                           | −0.6 to −0.9             | −1.75        |
| P+B b1σ8    | +0.35                                           | +0.3 to +0.6             | +1.5 to +2.3 |
| P+B σ8      | −0.5                                            | −0.5 to −0.9             | −2.0 to −2.7 |
| P+P_gm b1σ8 | +0.2 to +0.3                                    | +0.1 to +0.5             | −0.5 to −0.9 |
| full b1σ8   | +0.03 to +0.15                                  | +0.1 to +0.4             | −0.6 to −1.1 |

Over the whole coverage set, every shift is ≈ 0, so coverage is globally calibrated. Near the SHAMe point,
coverage mocks show part of the effect with the same sign for P and P+B: a genuine prior-volume or degeneracy
shift, since σ8 is barely constrained by P alone. But the CV shifts are 2–4× larger, and P+P_gm and full have the
opposite sign. Nearest-neighbour and linear fits in 14D are crude, especially in the noise parameters (CV
noisebest: An_homog 70th percentile, An_b1/An_bl 30th). So this is suggestive, not conclusive.

**Status.** Not a v2 regression. Not network luck or overconfidence. Partly a genuine posterior property at that
point. Whatever remains (a CV-specific data difference, or strong dependence on the noise or higher-order bias
parameters) would show up in a network-free test. Next step: a local regression of the training summaries
(320k rows) around the SHAMe parameters, compared with the CV mean data vector in units of the per-mock scatter.

## Scripts and outputs

- `code_auxiliary/coverage_bgain_vs_shame_dist.py`: per-mock widths on the coverage set, saved to
  `/scratch/kstoreyf/muchisimocks/results_v2/paper_checks/coverage_bgain_vs_shame_dist.npz`.
- `code_auxiliary/shame_b1_offset_check.py`: offset definitions for SHAMe/matched, plus the coverage projection test.
- `code_auxiliary/shame_b1s8_offset_check.py`: σ8·b1 offsets and the CV-indiv pipeline shift.
- `code_auxiliary/cvindiv_calibration_check.py`: CV-indiv calibration, for every combo with outputs.
- `code_auxiliary/make_cvindiv_top_rand16.py [pk_pgm|pk|pk_bispec]`: CV-indiv test configs; list
  `jobs/lists/cvindiv_top_othercombos_rand16.txt`.
- Logs: `/scratch/kstoreyf/muchisimocks/logs_v2/{paperquant_v2_newfid-8568895,cov_bgain_shame_dist-8569046,shame_b1_offset-8569040,cvindiv_calib-8569071,shame_b1s8_offset-8569168}.out`.
- Audit: `code_auxiliary/cvindiv_shift_per_network.py`, `cvindiv_shift_v1.py`, `coverage_shift_near_shame.py`
  (logs `cvindiv_shift_per_net-8569359`, `cvindiv_shift_v1-8569401`, `cov_shift_near_shame-8569416`).
- Reruns with all 4 CV-indiv combos: logs `cvindiv_calib-8589499.out`, `shame_b1s8_offset-8589500.out`;
  paperquant `paperquant_v2_allcvindiv-8568967.out`.
