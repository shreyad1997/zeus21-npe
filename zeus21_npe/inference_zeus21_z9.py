"""Inference on one mock z~9 field with the zeus21 model.

Steps (each writes to --out and can be rerun separately):
  mock    draw a mock field at theta_true: N ~ Poisson(lambda_sel), N selected galaxies with noise
  npe     emcee over all 5 parameters with the Deep Sets NPE (seed mixture), the count emulator,
          or both:   p(theta | x, N) ∝ q_shape(theta | x) * Poisson(N | lambda(theta))
          (uniform prior, so q_shape / prior ∝ q_shape inside the prior box)
  exact   at FIXED true cosmology (sigma8, Omega_m), compare the exact shape likelihood of the
          K galaxies with the NPE conditional q_shape(astro | x, cosmology = truth)
  plot    corner plots + summary json

    python zeus21_npe/inference_zeus21_z9.py all
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr, logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402
import zeus21_fm as ZF  # noqa: E402
from px2cosmo import fm as FM  # noqa: E402

REDSHIFT = 9
ZC = ZF.Z_CENTERS[REDSHIFT]
THETA_TRUE = np.array([0.825, 0.31, -1.0, 0.5, 0.5])   # zeus21 defaults (Planck-like sigma8, Omega_m)
NAMES = list(ZF.PARAM_NAMES)
LOW, HIGH = ZF.PRIOR_LOW, ZF.PRIOR_HIGH
WIDTH = HIGH - LOW
ASTRO = [2, 3, 4]                                         # log10_epsstar, alphastar, sigmaUV
NSUB = 4                                                  # z sub-cells per grid cell (selection varies in z)


# ---------------------------------------------------------------------------
# Mock
# ---------------------------------------------------------------------------
def selection_weights(dl_pc):
    """Mean selection probability on (Nz*NSUB, NMUV) sub-cells, plus z sub-cell edges."""
    from scipy.interpolate import CubicSpline
    dl_of_z = CubicSpline(FM.zlist, dl_pc)
    dzs = FM.dzuvlf / NSUB
    zlo = (FM.zlist[:, None] + dzs * np.arange(NSUB)[None]).ravel()
    P = np.zeros((zlo.size, FM.MUVcenters.size))
    for uz in (.125, .375, .625, .875):
        for um in (.125, .375, .625, .875):
            P += ZF._p_select(zlo[:, None] + dzs * uz, FM.MUVcenters[None] + FM.dMUV * um, ZC, dl_of_z)
    return P / 16, zlo, zlo + dzs


def make_mock(out, k_shape, seed=20261204):
    rng = np.random.default_rng(seed)
    cosmo, hmf = ZF.build_cosmology(THETA_TRUE[0], THETA_TRUE[1])
    lam, dl = ZF.counts_given_cosmology(THETA_TRUE, cosmo, hmf)
    P, _, _ = selection_weights(dl)
    lam_sel = float((np.repeat(lam, NSUB, axis=0) / NSUB * P).sum())
    n = int(rng.poisson(lam_sel))
    obs, lam_mc, latent = ZF.selected_catalogue(lam, dl, ZC, n, rng)
    np.savez(out / "mock_z9.npz", obs=obs.astype(np.float32), latent=latent, n=n, lam_sel=lam_sel,
             lam_sel_sampler=lam_mc, theta_true=THETA_TRUE, k_shape=min(k_shape, n))
    print(f"mock: lambda_sel={lam_sel:.1f} (sampler {lam_mc:.1f}), N={n}, shape set = first {min(k_shape, n)}")


def load_mock(out, k=None):
    """-> obs, N, number of galaxies used by the shape term (k overrides the stored value)."""
    m = np.load(out / "mock_z9.npz")
    n = int(m["n"])
    return m["obs"], n, min(k, n) if k else int(m["k_shape"])


# ---------------------------------------------------------------------------
# NPE / count terms
# ---------------------------------------------------------------------------
class NPETarget:
    """log posterior in unit-box coordinates u (prior uniform -> log density 0 inside)."""

    def __init__(self, out, ckpts, count_path, mode, fixed=None, k=None):
        from validate_npe import load_model
        import count_emulator_zeus21 as CE
        obs, n, k = load_mock(out, k)
        self.mode, self.n = mode, n
        self.fixed = fixed                       # None, or (indices, values) held at truth
        self.free = [i for i in range(5) if fixed is None or i not in fixed[0]]
        self.records = []
        if mode in ("shape", "joint"):
            for p in ckpts:
                m, c = load_model(p)
                assert c["param_names"] == NAMES and c["redshift"] == REDSHIFT
                x = torch.tensor((obs[:k] - c["obs_mean"]) / c["obs_std"], dtype=torch.float32)[None]
                with torch.inference_mode():
                    emb = m.encoder(x, torch.ones(x.shape[:2], dtype=torch.bool))
                self.records.append((m, c, emb))
        if mode in ("count", "joint"):
            self.count, _ = CE.load(count_path)

    def full(self, u):
        th = np.empty((len(u), 5))
        th[:, self.free] = LOW[self.free] + u * WIDTH[self.free]
        if self.fixed is not None:
            th[:, self.fixed[0]] = self.fixed[1]
        return th

    @torch.inference_mode()
    def __call__(self, u):
        u = np.atleast_2d(u)
        ok = np.all((u > 0) & (u < 1), axis=1)
        out = np.full(len(u), -np.inf)
        if not ok.any():
            return out
        th = self.full(u[ok])
        val = np.zeros(ok.sum())
        if self.records:
            logs = []
            for m, c, emb in self.records:
                tn = torch.tensor((th - c["omega_mean"]) / c["omega_std"], dtype=torch.float32)
                logs.append(m.flow(emb.expand(len(tn), -1)).log_prob(tn).numpy()
                            - np.log(c["omega_std"]).sum())
            val += logsumexp(np.stack(logs), axis=0) - np.log(len(logs))
        if self.mode in ("count", "joint"):
            val += self.count.log_likelihood(torch.tensor(th, dtype=torch.float32),
                                             float(self.n)).numpy()
        out[ok] = val
        return out


def run_emcee(logp, ndim, nwalk, nsteps, seed, pool=None, vectorize=True):
    import emcee
    rng = np.random.default_rng(seed)
    start = rng.uniform(.05, .95, (nwalk, ndim))
    s = emcee.EnsembleSampler(nwalk, ndim, logp, vectorize=vectorize, pool=pool)
    t0 = time.time()
    s.run_mcmc(start, nsteps, progress=False)
    tau = s.get_autocorr_time(tol=0)
    burn = max(int(5 * tau.max()), nsteps // 4)
    chain = s.get_chain(discard=burn, flat=True)
    diag = dict(steps=nsteps, walkers=nwalk, burn=burn, tau=tau.tolist(),
                ess=(len(chain) / tau).tolist(), acceptance=float(s.acceptance_fraction.mean()),
                reliable=bool(nsteps >= 50 * tau.max()), seconds=round(time.time() - t0, 1))
    return chain, diag


# ---------------------------------------------------------------------------
# Exact shape likelihood at fixed cosmology
# ---------------------------------------------------------------------------
_EX = {}


def _exact_init(out, k=None):
    obs, _, k = load_mock(out, k)
    x = obs[:k].astype(np.float64)
    cosmo, hmf = ZF.build_cosmology(THETA_TRUE[0], THETA_TRUE[1])
    _, dl = ZF.counts_given_cosmology(THETA_TRUE, cosmo, hmf)
    P, zlo, zhi = selection_weights(dl)
    zo, mo, sz, sm = x.T
    # p(z_obs | z uniform in sub-cell) and p(M_obs | M uniform in cell): theta-independent.
    Gz = (ndtr((zhi[None] - zo[:, None]) / sz[:, None]) - ndtr((zlo[None] - zo[:, None]) / sz[:, None])) \
        / (zhi - zlo)[None]
    mlo, mhi = FM.MUVcenters, FM.MUVcenters + FM.dMUV
    Gm = (ndtr((mhi[None] - mo[:, None]) / sm[:, None]) - ndtr((mlo[None] - mo[:, None]) / sm[:, None])) \
        / FM.dMUV
    _EX.update(cosmo=cosmo, hmf=hmf, P=P, Gz=Gz, Gm=Gm)


def exact_shape_loglike(theta):
    lam, _ = ZF.counts_given_cosmology(theta, _EX["cosmo"], _EX["hmf"])
    W = np.repeat(lam, NSUB, axis=0) / NSUB * _EX["P"]
    W /= W.sum()
    p = ((_EX["Gz"] @ W) * _EX["Gm"]).sum(1)
    return float(np.log(np.clip(p, 1e-300, None)).sum())


def _exact_logp(u):
    u = np.asarray(u)
    if np.any(u <= 0) or np.any(u >= 1):
        return -np.inf
    th = THETA_TRUE.copy()
    th[ASTRO] = LOW[ASTRO] + u * WIDTH[ASTRO]
    return exact_shape_loglike(th)


# ---------------------------------------------------------------------------
def to_phys(chain, idx):
    return LOW[idx] + chain * WIDTH[idx]


def summarize(samples, idx):
    q = np.percentile(samples, [16, 50, 84], axis=0)
    return {NAMES[i]: dict(truth=float(THETA_TRUE[i]), median=float(q[1, j]),
                           lo68=float(q[0, j]), hi68=float(q[2, j]),
                           sigma68=float((q[2, j] - q[0, j]) / 2),
                           pull=float((q[1, j] - THETA_TRUE[i]) / max((q[2, j] - q[0, j]) / 2, 1e-12)))
            for j, i in enumerate(idx)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["mock", "npe", "exact", "plot", "all"])
    ap.add_argument("--out", default=str(paths.RUNS / "inference"))
    ap.add_argument("--ckpts", nargs="+", default=[str(c) for c in paths.FINAL_CKPTS])
    ap.add_argument("--count", default=str(paths.COUNT_EMULATOR))
    ap.add_argument("--k", type=int, default=800, help="mock step: galaxies stored for the shape term")
    ap.add_argument("--k-shape", type=int, help="npe/exact: galaxies used by the shape term (overrides mock)")
    ap.add_argument("--mock-from", help="copy mock_z9.npz from this directory (reuse the same field)")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--modes", nargs="+", default=["shape", "count", "joint", "fixedcosmo"],
                    choices=["shape", "count", "joint", "fixedcosmo"], help="npe step only")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    steps = ["mock", "npe", "exact", "plot"] if a.step == "all" else [a.step]
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    if a.mock_from and not (out / "mock_z9.npz").exists():
        import shutil
        shutil.copy(Path(a.mock_from) / "mock_z9.npz", out / "mock_z9.npz")
    if "mock" in steps:
        make_mock(out, a.k)

    if "npe" in steps:
        for mode in a.modes:
            if mode == "fixedcosmo":
                continue
            tgt = NPETarget(out, a.ckpts, a.count, mode, k=a.k_shape)
            # counts alone leave 4 directions unconstrained -> long autocorrelation; it is cheap.
            nsteps = 60000 if mode == "count" else 8000
            chain, diag = run_emcee(tgt, 5, 40, nsteps, seed={"shape": 1, "count": 2, "joint": 3}[mode])
            s = to_phys(chain, list(range(5)))
            np.save(out / f"npe_{mode}.npy", s)
            summary[f"npe_{mode}"] = dict(diagnostics=diag, params=summarize(s, range(5)))
            print(mode, json.dumps(diag), flush=True)
            summary_path.write_text(json.dumps(summary, indent=1))
        if "fixedcosmo" in a.modes:
            # NPE conditional at the true cosmology, for the exact comparison
            tgt = NPETarget(out, a.ckpts, a.count, "shape", fixed=([0, 1], THETA_TRUE[:2]), k=a.k_shape)
            chain, diag = run_emcee(tgt, 3, 32, 6000, seed=7)
            s = to_phys(chain, ASTRO)
            np.save(out / "npe_shape_fixedcosmo.npy", s)
            summary["npe_shape_fixedcosmo"] = dict(diagnostics=diag, params=summarize(s, ASTRO))
            print("npe fixed cosmology", json.dumps(diag), flush=True)
            summary_path.write_text(json.dumps(summary, indent=1))

    if "exact" in steps:
        _exact_init(out, a.k_shape)
        t = time.time(); exact_shape_loglike(THETA_TRUE); print(f"one exact likelihood: {time.time() - t:.3f} s")
        with mp.get_context("spawn").Pool(a.workers, initializer=_exact_init, initargs=(out, a.k_shape)) as pool:
            chain, diag = run_emcee(_exact_logp, 3, 24, 2500, seed=11, pool=pool, vectorize=False)
        s = to_phys(chain, ASTRO)
        np.save(out / "exact_shape_fixedcosmo.npy", s)
        summary["exact_shape_fixedcosmo"] = dict(diagnostics=diag, params=summarize(s, ASTRO))
        print("exact", json.dumps(diag), flush=True)
        summary_path.write_text(json.dumps(summary, indent=1))

    if "plot" in steps:
        # Rebuild parameter summaries from the saved chains (diagnostics kept where present).
        for key, idx in (("npe_shape", range(5)), ("npe_count", range(5)), ("npe_joint", range(5)),
                         ("npe_shape_fixedcosmo", ASTRO), ("exact_shape_fixedcosmo", ASTRO)):
            f = out / f"{key}.npy"
            if f.exists():
                summary.setdefault(key, {})["params"] = summarize(np.load(f), list(idx))
        summary_path.write_text(json.dumps(summary, indent=1))
        import matplotlib
        matplotlib.use("Agg")
        import corner
        lab = [r"$\sigma_8$", r"$\Omega_m$", r"$\log_{10}\epsilon_*$", r"$\alpha_*$", r"$\sigma_{UV}$"]
        rng = [(LOW[i], HIGH[i]) for i in range(5)]
        fig = None
        for mode, col in (("count", "C2"), ("shape", "C0"), ("joint", "k")):
            s = np.load(out / f"npe_{mode}.npy")
            fig = corner.corner(s, fig=fig, color=col, labels=lab, range=rng, bins=30, smooth=1,
                                levels=(.68, .95), plot_datapoints=False, plot_density=False,
                                truths=THETA_TRUE, truth_color="r", hist_kwargs=dict(density=True))
        fig.legend([matplotlib.lines.Line2D([], [], color=c) for c in ("C2", "C0", "k")],
                   ["counts only", "shape only (Deep Sets NPE)", "shape + counts"], loc="upper right")
        fig.savefig(out / "corner_npe_joint.png", dpi=110)

        fig = None
        for name, col in (("exact_shape_fixedcosmo", "k"), ("npe_shape_fixedcosmo", "C0")):
            s = np.load(out / f"{name}.npy")
            fig = corner.corner(s, fig=fig, color=col, labels=[lab[i] for i in ASTRO], bins=30, smooth=1,
                                levels=(.68, .95), plot_datapoints=False, plot_density=False,
                                truths=THETA_TRUE[ASTRO], truth_color="r", hist_kwargs=dict(density=True))
        fig.legend([matplotlib.lines.Line2D([], [], color=c) for c in ("k", "C0")],
                   ["exact likelihood", "Deep Sets NPE"], loc="upper right")
        fig.suptitle(r"shape posterior at fixed true $\sigma_8,\Omega_m$")
        fig.savefig(out / "corner_exact_vs_npe.png", dpi=110)
        print("saved plots to", out)


if __name__ == "__main__":
    main()
