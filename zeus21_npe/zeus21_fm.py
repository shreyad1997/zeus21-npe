"""zeus21 forward model for the Deep Sets NPE.

theta -> zeus21 UVLF (cosmology -> halo mass function -> star formation -> M_UV)
      -> expected counts on the px2cosmo (z, M_UV) grid
      -> fixed-size catalogue of K *selected* galaxies with photo-z / M_UV noise,
         plus the expected number of selected galaxies (for the separate count model).

Same grid, selection and noise model as ``px2cosmo.fm`` and
``mkdata_population_conditional.py``, except that the survey volume and the
luminosity distance are recomputed for each cosmology from zeus21/CLASS
(fm.py fixes them, using astropy Planck13 for distances).

Free parameters, priors and fixed values are all set in PARAM_NAMES / PRIOR / FIXED.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

import zeus21
from zeus21.UVLFs import UVLF_binned
from px2cosmo import fm as FM

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
PARAM_NAMES = ("sigma8", "Omega_m", "log10_epsstar", "alphastar", "sigmaUV")

# Uniform priors (low, high).
PRIOR = {
    "sigma8":        (0.65, 1.00),
    "Omega_m":       (0.20, 0.45),
    "log10_epsstar": (-1.6, -0.4),   # epsstar 0.025 .. 0.4; zeus21 default 0.1
    "alphastar":     (0.1, 1.0),     # zeus21 default 0.5
    "sigmaUV":       (0.1, 1.0),     # zeus21 default 0.5
}

_DEFAULT = zeus21.Cosmo_Parameters_Input()
# Held fixed (not inferred). h and n_s at zeus21's defaults (Planck-like).
FIXED = {
    "h": float(_DEFAULT.h_fid),
    "n_s": float(_DEFAULT.ns),
    "Omega_b": float(_DEFAULT.omegab / _DEFAULT.h_fid**2),
    "betastar": -0.5,
    "log10_Mc": float(np.log10(3e11)),
    "dlog10epsstardz": 0.0,
}

PRIOR_LOW = np.array([PRIOR[p][0] for p in PARAM_NAMES])
PRIOR_HIGH = np.array([PRIOR[p][1] for p in PARAM_NAMES])

Z_CENTERS = {9: 9.0, 11: 11.0, 14: 14.0}
ZWIDTH = FM.dzuvlf / np.sqrt(12.0)   # rms redshift spread of one grid cell

_USER = zeus21.User_Parameters()


def sample_prior(n, rng):
    return PRIOR_LOW + (PRIOR_HIGH - PRIOR_LOW) * rng.random((n, len(PARAM_NAMES)))


# ---------------------------------------------------------------------------
# Cosmology: one CLASS run per theta
# ---------------------------------------------------------------------------
# sigma8 is exactly proportional to sqrt(A_s), so A_s for a target sigma8 only needs
# sigma8 at the default A_s as a function of Omega_m. That 1D curve is computed once
# and cached on disk; each simulation then needs a single CLASS run.
_S8_CACHE = Path(__file__).with_name("zeus21_s8_vs_Om.json")
_s8_spline = None


def _class_run(Omega_m, As):
    h, ob = FIXED["h"], FIXED["Omega_b"]
    cin = zeus21.Cosmo_Parameters_Input(
        omegab=ob * h**2, omegac=(Omega_m - ob) * h**2, h_fid=h, As=As, ns=FIXED["n_s"],
        zmin_CLASS=3.0, zmax_CLASS=20.0)
    cosmo, classy, _, hmf = zeus21.cosmo_wrapper(_USER, cin)
    return cosmo, hmf, float(classy.sigma8())


def _s8_at_default_As(Omega_m):
    global _s8_spline
    if _s8_spline is None:
        key = dict(h=FIXED["h"], n_s=FIXED["n_s"], Omega_b=FIXED["Omega_b"], As=float(_DEFAULT.As))
        cached = json.loads(_S8_CACHE.read_text()) if _S8_CACHE.exists() else None
        if cached is None or cached["key"] != key:
            grid = np.linspace(0.15, 0.50, 15)
            s8 = [_class_run(om, _DEFAULT.As)[2] for om in grid]
            cached = dict(key=key, Omega_m=grid.tolist(), sigma8=s8)
            tmp = _S8_CACHE.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(cached, indent=1))
            tmp.replace(_S8_CACHE)
        _s8_spline = CubicSpline(cached["Omega_m"], cached["sigma8"])
    return float(_s8_spline(Omega_m))


def build_cosmology(sigma8, Omega_m):
    As = _DEFAULT.As * (sigma8 / _s8_at_default_As(Omega_m))**2
    cosmo, hmf, s8 = _class_run(Omega_m, As)
    if abs(s8 - sigma8) > 1e-3:           # spline miss: correct with one more run
        cosmo, hmf, s8 = _class_run(Omega_m, As * (sigma8 / s8)**2)
    return cosmo, hmf


# ---------------------------------------------------------------------------
# Expected counts on the fm grid
# ---------------------------------------------------------------------------
def expected_counts(theta):
    """theta (P,) -> (lam, dl_pc): expected galaxies per (z, M_UV) cell before selection,
    and the luminosity distance [pc] on FM.zlist, both for this cosmology."""
    t = dict(zip(PARAM_NAMES, theta))
    cosmo, hmf = build_cosmology(t["sigma8"], t["Omega_m"])
    return counts_given_cosmology(theta, cosmo, hmf)


def counts_given_cosmology(theta, cosmo, hmf):
    """Same as expected_counts, reusing an already-built (cosmo, hmf) for theta's sigma8, Omega_m.
    Cheap (no CLASS run): used for likelihood evaluations at fixed cosmology."""
    t = dict(zip(PARAM_NAMES, theta))
    astro = zeus21.Astro_Parameters(
        _USER, cosmo, accretion_model=0,
        epsstar=10**t["log10_epsstar"], alphastar=t["alphastar"], sigmaUV=t["sigmaUV"],
        betastar=FIXED["betastar"], Mc=10**FIXED["log10_Mc"],
        dlog10epsstardz=FIXED["dlog10epsstardz"])
    with np.errstate(divide="ignore"):
        uvlf = np.array([UVLF_binned(astro, cosmo, hmf, z, ZWIDTH, FM.MUVcenters, FM.MUVwidths,
                                     DUST_FLAG=False) for z in FM.zlist])
    uvlf = np.nan_to_num(np.clip(uvlf, 0, None))               # Mpc^-3 mag^-1
    chi = cosmo.chiofzint(FM.zlist)                             # Mpc
    dV = FM.OmegaSurvey * chi**2 * FM.dzuvlf / cosmo.Hofzint(FM.zlist)
    lam = uvlf * np.outer(dV, FM.MUVwidths)
    dl_pc = (1 + FM.zlist) * chi * 1e6
    return lam, dl_pc


# ---------------------------------------------------------------------------
# Selected catalogue (same algorithm as mkdata_population_conditional.py)
# ---------------------------------------------------------------------------
def _p_select(zz, mm, redshift, dl_of_z):
    return np.exp(-(zz - redshift)**2) * FM._select_muv(
        mm + 5 * np.log10(dl_of_z(zz) / 10.), c_erf0=1., c_erf1=32)


def selected_catalogue(lam, dl_pc, redshift, k, rng):
    """Draw k selected galaxies conditional on detection, by exact cell-envelope rejection.

    Returns (obs (k, 4) = [z_obs, M_obs, sigma_z, sigma_M], lam_sel), where lam_sel is the
    expected number of selected galaxies in the field (Monte Carlo estimate from the
    acceptance rate, unbiased)."""
    dl_of_z = CubicSpline(FM.zlist, dl_pc)
    z, m = FM.zlist[:, None], FM.MUVcenters[None, :]
    nearest = np.clip(redshift, z, z + FM.dzuvlf)
    # Upper bound of the selection probability inside each cell: closest redshift to the
    # window centre, and brightest apparent magnitude (lowest z edge, brightest M edge).
    envelope = np.exp(-(nearest - redshift)**2) * FM._select_muv(
        m + 5 * np.log10(dl_pc[:, None] / 10.), c_erf0=1., c_erf1=32)
    weight = (lam * envelope).ravel()
    total = weight.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("no selectable galaxies for this theta")
    mass = weight / total
    accepted, count, n_prop, n_acc = [], 0, 0, 0
    while count < k or n_prop < 20000:
        size = max(4096, 2 * (k - count))
        iz, im = np.unravel_index(rng.choice(mass.size, size=size, p=mass), lam.shape)
        zz = FM.zlist[iz] + FM.dzuvlf * rng.random(size)
        mm = FM.MUVcenters[im] + FM.dMUV * rng.random(size)
        ratio = _p_select(zz, mm, redshift, dl_of_z) / envelope[iz, im]
        if not np.all(np.isfinite(ratio)) or np.any(ratio > 1 + 1e-9):
            raise ValueError("invalid selection envelope")
        keep = rng.random(size) < ratio
        n_prop += size
        n_acc += int(keep.sum())
        if count < k:
            accepted.append(np.column_stack([zz[keep], mm[keep]]))
            count += int(keep.sum())
    lam_sel = total * n_acc / n_prop
    latent = np.concatenate(accepted)[:k]
    sz, sm = rng.uniform(.03, 1., k), rng.uniform(.01, .5, k)
    obs = np.column_stack([latent[:, 0] + sz * rng.normal(size=k),
                           latent[:, 1] + sm * rng.normal(size=k), sz, sm])
    return obs, lam_sel, latent
