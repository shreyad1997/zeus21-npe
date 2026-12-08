"""Bias test: many independent mock fields at the fiducial θ, final NPE ensemble on each.

For every mock: N ~ Poisson(λ_sel), N selected galaxies with noise (same as inference_zeus21_z9.make_mock),
then emcee on the shape-only and the shape + counts posteriors (first min(K, N) galaxies for the shape term).
σ_UV is inferred and marginalized out. Reports, per parameter, the mean and scatter of the
pull (median − truth)/σ68 and the fraction of mocks with the truth inside the 68% / 95% interval.

    python zeus21_npe/multi_mock_zeus21_z9.py --n-mocks 30 --ckpts models/npe_..._bright9_seed{42,43,44}.pt
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402
import zeus21_fm as ZF  # noqa: E402
import inference_zeus21_z9 as IZ  # noqa: E402

KEEP = [0, 1, 2, 3]


def make_mocks(root, n_mocks, k_shape, seed0):
    cosmo, hmf = ZF.build_cosmology(IZ.THETA_TRUE[0], IZ.THETA_TRUE[1])
    lam, dl = ZF.counts_given_cosmology(IZ.THETA_TRUE, cosmo, hmf)
    P, _, _ = IZ.selection_weights(dl)
    lam_sel = float((np.repeat(lam, IZ.NSUB, axis=0) / IZ.NSUB * P).sum())
    dirs = []
    for i in range(n_mocks):
        d = root / f"mock{i:03d}"
        d.mkdir(parents=True, exist_ok=True)
        dirs.append(d)
        if (d / "mock_z9.npz").exists():
            continue
        rng = np.random.default_rng(seed0 + i)
        n = int(rng.poisson(lam_sel))
        obs, lam_mc, latent = ZF.selected_catalogue(lam, dl, IZ.ZC, n, rng)
        np.savez(d / "mock_z9.npz", obs=obs.astype(np.float32), latent=latent, n=n, lam_sel=lam_sel,
                 lam_sel_sampler=lam_mc, theta_true=IZ.THETA_TRUE, k_shape=min(k_shape, n))
    return dirs


def run_one(args):
    import torch
    torch.set_num_threads(1)
    d, ckpts, count, k_shape = args
    res = {}
    for mode, seed in (("shape", 1), ("joint", 3)):
        f = d / f"npe_{mode}.npy"
        if f.exists():
            s = np.load(f)
        else:
            tgt = IZ.NPETarget(d, ckpts, count, mode, k=k_shape)
            chain, diag = IZ.run_emcee(tgt, 5, 40, 8000, seed=seed)
            s = IZ.to_phys(chain, list(range(5)))
            np.save(f, s)
            (d / f"diag_{mode}.json").write_text(json.dumps(diag))
        q = np.percentile(s[:, KEEP], [2.5, 16, 50, 84, 97.5], axis=0)
        diag = json.loads((d / f"diag_{mode}.json").read_text())
        res[mode] = dict(q=q.tolist(), reliable=diag["reliable"])
    m = np.load(d / "mock_z9.npz")
    res["n"] = int(m["n"])
    return str(d), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mocks", type=int, default=30)
    ap.add_argument("--ckpts", nargs="+", default=[str(c) for c in paths.FINAL_CKPTS])
    ap.add_argument("--count", default=str(paths.COUNT_EMULATOR))
    ap.add_argument("--k-shape", type=int, default=800)
    ap.add_argument("--seed0", type=int, default=31000)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--out", default=str(paths.RUNS / "multi_mock"))
    a = ap.parse_args()
    root = Path(a.out)
    dirs = make_mocks(root, a.n_mocks, a.k_shape, a.seed0)
    print(f"{len(dirs)} mocks ready", flush=True)
    jobs = [(d, [str(Path(c).resolve()) for c in a.ckpts], a.count, a.k_shape) for d in dirs]
    with get_context("spawn").Pool(a.workers) as pool:
        results = dict(pool.map(run_one, jobs, chunksize=1))

    truth = IZ.THETA_TRUE[KEEP]
    summary = dict(n_mocks=len(dirs), truth=truth.tolist(), params=[IZ.NAMES[i] for i in KEEP],
                   N=[r["n"] for r in results.values()])
    for mode in ("shape", "joint"):
        q = np.array([r[mode]["q"] for r in results.values()])          # (M, 5, 4)
        sig = (q[:, 3] - q[:, 1]) / 2
        pull = (q[:, 2] - truth) / sig
        M = len(q)
        summary[mode] = dict(
            mean_pull=pull.mean(0).round(3).tolist(),
            mean_pull_err=(pull.std(0, ddof=1) / np.sqrt(M)).round(3).tolist(),
            sd_pull=pull.std(0, ddof=1).round(3).tolist(),
            mean_median_minus_truth=(q[:, 2] - truth).mean(0).round(4).tolist(),
            mean_sigma68=sig.mean(0).round(4).tolist(),
            in68=((truth >= q[:, 1]) & (truth <= q[:, 3])).mean(0).round(3).tolist(),
            in95=((truth >= q[:, 0]) & (truth <= q[:, 4])).mean(0).round(3).tolist(),
            all_chains_reliable=bool(all(r[mode]["reliable"] for r in results.values())),
            pulls=pull.round(3).tolist())
        print(mode, json.dumps({k: v for k, v in summary[mode].items() if k != "pulls"}), flush=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lab = [r"$\sigma_8$", r"$\Omega_m$", r"$\log_{10}\epsilon_*$", r"$\alpha_*$"]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for j in range(4):
        for mode, col in (("shape", "C0"), ("joint", "k")):
            p = np.array(summary[mode]["pulls"])[:, j]
            ax[j].hist(p, bins=np.linspace(-4, 4, 17), histtype="step", color=col, lw=1.5,
                       label="shape only" if mode == "shape" else "shape + counts")
        xs = np.linspace(-4, 4, 200)
        ax[j].plot(xs, len(dirs) * 0.5 * np.exp(-xs**2 / 2) / np.sqrt(2 * np.pi), "r--", lw=1, label="N(0,1)")
        ax[j].axvline(0, color="grey", lw=.5)
        ax[j].set_xlabel(f"pull {lab[j]}")
    ax[0].legend(fontsize=8)
    fig.suptitle(f"{len(dirs)} mock fields at the fiducial θ: (median − truth) / σ68")
    fig.tight_layout()
    fig.savefig(root / "pulls.png", dpi=120)


if __name__ == "__main__":
    main()
