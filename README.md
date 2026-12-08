# zeus21-npe

Cosmology from a high-redshift galaxy catalogue with simulation-based inference.

This extends [px2cosmo](https://github.com/changhoonhahn/px2cosmo), which infers parameters from a
catalogue of photometric galaxies, by replacing its parametric UV luminosity function with the
physical halo model of [zeus21](https://github.com/julianbmunoz/zeus21). The UVLF then depends directly
on cosmology, so a z ≈ 9 catalogue constrains **σ8 and Ω_m** together with galaxy physics.

![training](figures/talk/methods_A_training.png)
![inference](figures/talk/methods_B_inference.png)

## Method

**Parameters:** σ8, Ω_m, log10 ε\*, α\* (star-formation efficiency), σ_UV (scatter in brightness, a nuisance).
Fixed: h, n_s, Ω_b, β\* = −0.5, M_c = 3×10¹¹ M☉, dε\*/dz = 0.

1. **Simulate** (`mkdata_zeus21.py`, `zeus21_fm.py`): draw θ from uniform priors and compute the zeus21 UVLF.
   Sample galaxies with photometric errors and apply px2cosmo's survey selection. This gives 10,000 mock
   catalogues, each galaxy stored as x = (z_obs, M_obs, σ_z, σ_M).
2. **Compress + learn** (`npe_models.py`, `train_npe.py`): a Deep Sets encoder, with a per-galaxy MLP φ, mean
   pooling, 9 bright-end M_obs quantiles and ρ, gives a 64-d summary of any number of galaxies.
   A normalizing flow (zuko NSF) learns q(θ | galaxies). Three seeds are trained and ensembled.
3. **Count emulator** (`count_emulator_zeus21.py`): an MLP for the expected number of selected galaxies,
   λ(θ). RMS error is 0.2%.
4. **Infer** (`inference_zeus21_z9.py`): emcee on p(θ | data) ∝ q(θ | galaxies) × Poisson(N | λ(θ)).
   σ_UV is marginalized.

## Results (z ≈ 9 mock field, N ≈ 800 galaxies)

| | σ8 (true 0.825) | Ω_m (true 0.31) |
|---|---|---|
| shape + counts | 0.905 ± 0.056 | 0.306 ± 0.030 |

- Posteriors are calibrated on 1,000 held-out catalogues: 68% coverage is 0.66–0.69, 95% coverage is 0.94–0.96.
- A test on 30 independent mock fields shows no significant bias.

Full details are in [`results/RESULTS.md`](results/RESULTS.md).

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

This installs px2cosmo and zeus21 from GitHub, pinned to the commits used here. zeus21 needs a working
CLASS install (`classy`); see its README.

## Reproduce

The final trained models (three NPE seeds plus the count emulator, about 5 MB) are in `models/`, so inference
runs without retraining:

```bash
python zeus21_npe/inference_zeus21_z9.py all              # one mock field: mock → NPE MCMC → exact → plot
python zeus21_npe/multi_mock_zeus21_z9.py --n-mocks 30    # bias test over independent fields
```

To retrain from scratch (the training set is about 5 GB and takes about 10 h on 10 cores):

```bash
python zeus21_npe/mkdata_zeus21.py --out data/zeus21_v1 --n 10000 --k 1000 --workers 10
python zeus21_npe/train_npe.py --data data/zeus21_v1 --redshift 9 --k 800 --bright 9 --seed 42   # and 43, 44
python zeus21_npe/count_emulator_zeus21.py --data data/zeus21_v1 --redshift 9 \
    --split runs/train/split_zeus21_v1_n10000_seed42.npz --out runs
python zeus21_npe/validate_npe.py runs/train/<checkpoint>.pt
python zeus21_npe/final_zeus21_z9.py calib --ckpts models/npe_*bright9_seed4?.pt
```

Data and run outputs default to `data/` and `runs/`. Set `ZEUS21_NPE_DATA` / `ZEUS21_NPE_RUNS` to use other locations.

## Layout

```
zeus21_npe/   forward model, data generation, NPE, count emulator, inference
models/       final trained checkpoints (+ their configs)
results/      RESULTS.md, summary JSONs, corner + pull plots
figures/talk/ schematic scripts and figures
```

## Status

Research code. Parts of the pipeline were written with AI assistance and are still being checked.

## Acknowledgements

Built on px2cosmo (C. Hahn) and zeus21 (J. B. Muñoz et al.).
