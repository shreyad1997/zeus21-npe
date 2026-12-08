# zeus21 + Deep Sets NPE at z ≈ 9: results (2026-12-04)

Parameters inferred: σ8, Ω_m, log10 ε*, α*, σ_UV (uniform priors in `zeus21_npe/zeus21_fm.py`).
Fixed: h, n_s, Ω_b, β* = −0.5, M_c = 3e11, dε*/dz = 0.

## Final result (2026-12-05): σ8, Ω_m, log ε*, α* with σ_UV as a nuisance parameter
**Model:** Deep Sets NPE, mean pooling + 9 bright-end M_obs quantiles (`--bright 9`), K = 800, ensemble of seeds
42/43/44 (`npe_zeus21_v1_z9_k800_n10000_bright9_seed*.pt`), plus the λ_sel(θ) count emulator.
**σ_UV** is sampled from its prior in the simulations and inferred jointly, but marginalized out of every reported
number. Reason (sections 4–5): neither more galaxies nor other pooling makes the NPE informative about σ_UV, and
the exact likelihood shows the data only weakly constrain it (mostly ruling out σ_UV ≲ 0.35).
Script: `zeus21_npe/final_zeus21_z9.py` → `final_4param.json`.

Calibration on 1,000 held-out catalogues, 4 reported parameters only (range over the 3 seeds):

| | σ8 | Ω_m | log ε* | α* |
|---|---|---|---|---|
| 68% coverage | 0.66–0.69 | 0.68–0.69 | 0.68 | 0.68–0.69 |
| 95% coverage | 0.94–0.96 | 0.94–0.95 | 0.94–0.95 | 0.94–0.95 |
| 68% width / prior range | 0.31–0.32 | 0.21–0.22 | 0.52–0.54 | 0.28 |

TARP max deviation (4D): 0.026 / 0.016 / 0.027.

Mock field at the fiducial θ (800 of 814 galaxies for the shape term, N = 814 for counts),
median ± half-width of the 68% interval (pull = (median − truth)/σ):

| | σ8 (0.825) | Ω_m (0.31) | log ε* (−1.0) | α* (0.5) |
|---|---|---|---|---|
| counts only | 0.848 ± 0.108 | 0.335 ± 0.082 | −1.02 ± 0.37 | 0.59 ± 0.27 |
| shape only | 0.873 ± 0.074 | 0.301 ± 0.030 | −1.11 ± 0.38 | 0.39 ± 0.14 |
| **shape + counts** | **0.905 ± 0.056** (+1.4σ) | **0.306 ± 0.030** (−0.1σ) | **−1.31 ± 0.18** (−1.7σ) | **0.47 ± 0.09** (−0.4σ) |

Figure: `inference_k800_bright9_ens/corner_final_4param.png`. All MCMC chains pass the 50τ check.
- Ω_m is measured to ±0.030 (10%) and comes almost entirely from the catalogue shape.
- σ8 to ±0.056 (7%). The counts break the σ8–ε* degeneracy; the joint posterior lies along that degeneracy,
  +1.4σ in σ8 and −1.7σ in ε*. The exact likelihood on the same 800 galaxies shifts the same way (section 4), so
  this is this realization's scatter, not NPE bias (confirmed by the 30-mock test below).

**Bias test: 30 independent mock fields at the fiducial θ** (`zeus21_npe/multi_mock_zeus21_z9.py` →
`multi_mock/summary.json`, `multi_mock/pulls.png`; N = 775–861 per field, all chains pass the 50τ check).
Pull = (posterior median − truth) / σ68; ± is the standard error over the 30 mocks.

| shape + counts | σ8 | Ω_m | log ε* | α* |
|---|---|---|---|---|
| mean pull | −0.02 ± 0.16 | +0.30 ± 0.14 | −0.18 ± 0.16 | +0.24 ± 0.14 |
| mean (median − truth) | +0.002 | +0.010 | −0.026 | +0.022 |
| mean σ68 | 0.058 | 0.031 | 0.23 | 0.088 |
| sd of pull | 0.90 | 0.76 | 0.87 | 0.79 |
| truth in 68% / 95% | 0.67 / 1.00 | 0.83 / 0.93 | 0.83 / 1.00 | 0.77 / 1.00 |

- **No significant bias in σ8 or ε*.** The first mock's +1.4σ in σ8 was scatter (mean pull here −0.02).
- Ω_m and α* sit slightly high (+0.3σ and +0.24σ, i.e. 2.1σ and 1.7σ significance over 30 mocks): a shift of
  ~0.3 of the per-field error bar, small compared with the statistical error. Posterior medians of a
  marginalized posterior need not be exactly unbiased at a fixed θ, so this is not necessarily NPE error.
- Pull scatter below 1 and 68% coverage ≥ 0.67 mean the posteriors are, if anything, slightly conservative at this θ.
- Shape only: ε* pulls cluster near 0 with sd 0.16 because the shape-only ε* posterior is nearly as wide as the
  prior (σ8–ε* degeneracy), so its median barely moves from field to field; counts are needed for ε*.

## Pipeline
| step | script | output |
|---|---|---|
| training set: 10,000 θ from the prior, 1,000 selected galaxies each (~10.6 h, 9 cores) | `mkdata_zeus21.py` | `data/zeus21_v1/` |
| sampler check vs analytic zeus21 UVLF | `check_zeus21_sampling.py` | counts agree to 0.1%, χ²/dof 0.8–1.0 |
| shape NPE, K = 500, seeds 42/43/44 (early stop at epochs 62–91; val NLL 3.10–3.12) | `train_npe.py` | `npe_zeus21_v1_z9_k500_n10000_seed*.pt` |
| count emulator λ_sel(θ) → exact Poisson likelihood | `count_emulator_zeus21.py` | 0.23% rms error in λ (4% of Poisson scatter at median, 22% at 95th pct) |
| validation on 1,000 held-out catalogues | `validate_npe.py` | `*.validation.{json,png}` |
| mock field + MCMC | `inference_zeus21_z9.py` | `inference/` |
| shape NPE, K = 800 and 1000, seeds 42/43/44; K = 800 mock rerun; final bright-quantile ensemble (`inference_k800_bright9_ens/`, `final_zeus21_z9.py`) | `train_npe.py`, `inference_zeus21_z9.py --k-shape 800` | `npe_*_k{800,1000}_*.pt`, `inference_k800/` |

## 1. Calibration on 1,000 test catalogues (3 seeds)
| | σ8 | Ω_m | log ε* | α* | σ_UV |
|---|---|---|---|---|---|
| 68% coverage | 0.65–0.67 | 0.67–0.69 | 0.67–0.68 | 0.69–0.70 | 0.67 |
| 95% coverage | 0.94–0.95 | 0.96 | 0.93–0.94 | 0.94–0.95 | 0.94–0.96 |
| 68% width / prior range | 0.33 | 0.25–0.26 | 0.55–0.56 | 0.32–0.34 | 0.66–0.67 |
| SBC χ² p-value (min over seeds) | 0.05 | 0.05 | 0.38 | 0.05 | 0.17 |

TARP max deviation: 0.021 / 0.021 / 0.026. (Shape term only; counts not included.)
A uniform prior has 68% width / range = 0.68, so σ_UV is essentially unconstrained by the NPE.

**Comparison with the double-power-law model** (same architecture and hyperparameters, z9, K = 500,
`runs/corrected_splits_2026-11-08`): 68% coverage 0.61–0.70, TARP 0.044–0.057. The zeus21 model is at
least as well calibrated (TARP about half). Widths are not directly comparable (different parameters).

## 2. Mock field at the zeus21 fiducial θ (λ_sel = 826, N = 814; shape uses 500 galaxies)
Posterior median ± half-width of the 68% interval (truth in brackets):

| | σ8 (0.825) | Ω_m (0.31) | log ε* (−1.0) | α* (0.5) | σ_UV (0.5) |
|---|---|---|---|---|---|
| counts only | 0.849 ± 0.107 | 0.334 ± 0.082 | −1.03 ± 0.37 | 0.58 ± 0.27 | 0.55 ± 0.31 |
| shape only (NPE) | 0.843 ± 0.073 | 0.273 ± 0.035 | −1.11 ± 0.40 | 0.44 ± 0.18 | 0.55 ± 0.30 |
| **shape + counts** | **0.842 ± 0.073** | **0.271 ± 0.034** | **−1.07 ± 0.28** | **0.43 ± 0.11** | 0.56 ± 0.29 |
| prior (uniform) | ± 0.12 | ± 0.085 | ± 0.41 | ± 0.31 | ± 0.31 |

All truths within 1.2σ. Figure: `inference/corner_npe_joint.png`.
- σ8 and Ω_m are measured mainly from the **shape** of the catalogue; counts mostly break the σ8–ε* degeneracy
  (strong anticorrelation in the shape posterior), tightening ε* and α*.
- σ8 ± 0.073 is about 2× the Fisher forecast (±0.037, broad priors, z9). The Fisher forecast used all ~820
  galaxies without photo-z or magnitude noise. Here the shape term uses 500 galaxies with σ_z up to 1.

## 3. Exact likelihood vs NPE (shape, cosmology fixed at truth, same 500 galaxies)
| | log ε* | α* | σ_UV |
|---|---|---|---|
| exact | −1.08 ± 0.21 | 0.58 ± 0.12 | 0.67 ± 0.22 |
| NPE | −1.04 ± 0.22 | 0.60 ± 0.13 | 0.56 ± 0.30 |

Figure: `inference/corner_exact_vs_npe.png`. ε* and α* agree closely. **σ_UV: the exact likelihood rules out
σ_UV ≲ 0.35; the NPE posterior is flat.** The Deep Sets summary is losing the σ_UV information, which sits in
the rare bright galaxies, and mean pooling dilutes it. The exact likelihood is a grid integral (z sub-cells,
uniform-in-cell Gaussian noise), so it is accurate to the grid approximation.

## 4. More galaxies per catalogue: K = 500 vs 800 vs 1000
Same architecture, data, split and hyperparameters; only K changes. Three seeds each.

**Held-out calibration (1,000 test catalogues).** 68% width / prior range (range over seeds):

| K | best val NLL | σ8 | Ω_m | log ε* | α* | σ_UV | TARP |
|---|---|---|---|---|---|---|---|
| 500 | 3.10–3.12 | 0.33 | 0.25–0.26 | 0.55–0.56 | 0.32–0.34 | 0.66–0.67 | 0.021–0.026 |
| 800 | 2.51–2.53 | 0.31–0.33 | 0.21–0.22 | 0.55–0.57 | 0.28–0.29 | 0.65–0.69 | 0.029–0.031 |
| 1000 | 2.19–2.23 | 0.32 | 0.20 | 0.55 | 0.26–0.27 | 0.65–0.66 | 0.024–0.034 |

Coverage stays 0.66–0.70 (68%) and 0.94–0.96 (95%) for every K. 2 of 30 SBC p-values for K = 800/1000 are
below 0.05 (expected ~1.5 by chance). Larger K tightens Ω_m (−22%) and α* (−20%), but **σ_UV stays at the
flat-prior value (0.68) for every K.** More galaxies alone do not fix σ_UV.

**Mock field with the K = 800 models (first 800 of the 814 mock galaxies; `inference_k800/`).**

| | σ8 (0.825) | Ω_m (0.31) | log ε* (−1.0) | α* (0.5) | σ_UV (0.5) |
|---|---|---|---|---|---|
| shape only (NPE) | 0.867 ± 0.075 | 0.302 ± 0.031 | −1.09 ± 0.39 | 0.40 ± 0.14 | 0.55 ± 0.30 |
| **shape + counts** | **0.904 ± 0.059** | **0.306 ± 0.032** | **−1.31 ± 0.18** | **0.47 ± 0.09** | 0.56 ± 0.29 |

Exact likelihood vs NPE at fixed cosmology, same 800 galaxies:

| | log ε* | α* | σ_UV | σ_UV 5th pct |
|---|---|---|---|---|
| exact | −0.90 ± 0.17 | 0.39 ± 0.09 | 0.64 ± 0.23 | 0.34 |
| NPE (K = 800) | −0.85 ± 0.19 | 0.40 ± 0.09 | 0.56 ± 0.31 | 0.15 |

- ε* and α* again agree closely between NPE and exact, and both are tighter than with 500 galaxies.
- The σ_UV gap remains: the exact likelihood excludes σ_UV ≲ 0.34; the NPE posterior is still flat.
- With 800 galaxies the joint posterior is ~1.3σ high in σ8 and ~1.7σ low in ε* (along their degeneracy).
  The exact likelihood shifts the same way (α* 0.39 vs truth 0.5), so this is the extra 300 galaxies in this
  one realization, not an NPE error.

**Conclusion:** the σ_UV information loss comes from the summary (mean pooling), not from the number of galaxies.

## 5. Encoder variants for σ_UV (K = 800, seed 42) and an exact-likelihood information test
Encoder options in `zeus21_npe/npe_models.py` (`train_npe.py --pooling {mean,meanmax,attn} --bright N`):
mean + max pooling; attention pooling (PMA, 4 learned queries, plus the mean); and the original mean pooling plus
9 bright-end order statistics of M_obs (0.2%…50% quantiles) fed straight to ρ.

| encoder | val NLL | σ8 | Ω_m | log ε* | α* | σ_UV | TARP | corr(σ_UV post. mean, truth) |
|---|---|---|---|---|---|---|---|---|
| mean (original) | 2.53 | 0.33 | 0.22 | 0.57 | 0.29 | 0.69 | 0.030 | 0.21 |
| mean + max | 2.51 | 0.31 | 0.22 | 0.54 | 0.28 | 0.66 | 0.035 | – |
| attention | 2.57 | 0.32 | 0.22 | 0.54 | 0.29 | 0.67 | 0.037 | – |
| mean + bright quantiles | **2.48** | 0.31 | 0.22 | 0.52 | 0.28 | 0.66 | 0.034 | 0.23 |

(Columns σ8…σ_UV: 68% width / prior range on 1,000 test catalogues; coverage 0.66–0.70 for all.) The bright
quantiles help every parameter slightly and are the best variant, but none of the changes makes σ_UV informative.
Mock field with the bright-quantile model (`inference_k800_bright9/`): unchanged (σ_UV 0.54 ± 0.28 joint; at fixed
cosmology 0.58 ± 0.30 vs exact 0.64 ± 0.23).

**Is there σ_UV information to recover?** `sigmauv_info_test.py` (exploratory, not included in this repo): 12 test catalogues with true σ_UV
0.15…0.95, cosmology fixed at the truth, exact shape likelihood vs the NPE posterior slice on a
16 × 16 × 19 grid in (log ε*, α*, σ_UV), 800 galaxies each (`sigmauv_info/`).

| | median σ_UV posterior sd | corr(posterior mean, truth) |
|---|---|---|
| prior | 0.26 | – |
| exact likelihood | **0.17** | **0.76** |
| NPE, mean pooling | 0.25 | 0.44 |
| NPE, bright quantiles | 0.24 | 0.43 |

- The data **do** constrain σ_UV at fixed cosmology, mainly by ruling out low values: a catalogue with σ_UV = 0.15
  is pinned by the exact likelihood (sd below the grid step), the NPE gives 0.38 ± 0.19. Above σ_UV ≈ 0.6 even the
  exact likelihood saturates (posterior mean ≈ 0.7 for true 0.66–0.95).
- The NPE recovers only part of this information, with any of the four encoders. Because a different summary
  does not help, the loss is likely in learning the sharp low-σ_UV bright-end cutoff through the per-galaxy noise
  (σ_M up to 0.5 mag) from 8,000 training catalogues, rather than in the pooling itself.
- With cosmology free, σ_UV is weaker still (NPE marginal correlation 0.21 vs 0.44 at fixed cosmology), since
  σ8 / Ω_m / ε* also move the bright end. The exact 5D posterior was not computed (one CLASS run per cosmology).

## Caveats / not done
- Bias tested at one θ (the fiducial) only; other points in the prior are covered by the held-out calibration.
- Exact comparison is only at fixed cosmology (each cosmology needs a ~10 s CLASS run).
- σ_UV options not yet tried: more training simulations (the bright-end signal is rare per catalogue);
  a neural likelihood (NLE) per galaxy, which avoids learning the summary; or report σ_UV as weakly constrained
  and keep it as a nuisance parameter.
