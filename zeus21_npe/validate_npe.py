"""Validate a train_npe.py checkpoint on its held-out test catalogues.

Reports, per parameter: 68%/95% coverage, posterior width as a fraction of the prior
range, recovery (posterior mean vs truth), SBC rank histograms (with a chi^2 uniformity
test), and the TARP expected-coverage curve. Writes <checkpoint>.validation.{json,npz,png}.

Example:
    python zeus21_npe/validate_npe.py runs/train/npe_zeus21_v1_z9_k500_n10000_seed42.pt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npe_models import build_model  # noqa: E402


def load_model(ckpt):
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    cf = c["config"]
    m = build_model(len(c["param_names"]), cf)
    m.load_state_dict(c["model_state"])
    m.eval()
    return m, c


@torch.inference_mode()
def posterior_samples(model, c, obs, n_samples, batch=25, seed=20261202):
    """obs (n, K, 4) physical units -> samples (n_samples, n, P) physical units."""
    torch.manual_seed(seed)
    out = []
    for lo in range(0, len(obs), batch):
        x = torch.tensor((obs[lo:lo + batch] - c["obs_mean"]) / c["obs_std"], dtype=torch.float32)
        mask = torch.ones(x.shape[:2], dtype=torch.bool)
        s = model.flow(model.encoder(x, mask)).sample((n_samples,)).numpy()
        out.append(s * c["omega_std"] + c["omega_mean"])
    return np.concatenate(out, axis=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--n-samples", type=int, default=1000)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    ckpt = Path(a.checkpoint)
    model, c = load_model(ckpt)
    names, ids = c["param_names"], c["test_ids"]
    data = Path(c["data_dir"])
    truth = np.load(data / "theta.npy", mmap_mode="r")[ids][:, c["param_cols"]]
    obs = np.asarray(np.load(data / f"obs_z{c['redshift']}.npy", mmap_mode="r")[ids, :c["K_MAX"]],
                     dtype=np.float32)
    samples = posterior_samples(model, c, obs, a.n_samples)          # (S, n, P)
    S, n, P = samples.shape
    lo, width = np.asarray(c["prior_low"]), np.asarray(c["prior_high"]) - np.asarray(c["prior_low"])

    q = np.quantile(samples, [.025, .16, .5, .84, .975], axis=0)
    cov68 = ((truth >= q[1]) & (truth <= q[3])).mean(0)
    cov95 = ((truth >= q[0]) & (truth <= q[4])).mean(0)
    w68 = np.median((q[3] - q[1]) / width, axis=0)
    mean = samples.mean(0)
    rmse = np.sqrt(((mean - truth)**2).mean(0)) / width
    out_of_prior = ((samples < lo) | (samples > lo + width)).mean((0, 1))

    # SBC: rank of the truth among the posterior samples, thinned to L draws.
    L = 99
    ranks = (samples[:: max(1, S // L)][:L] < truth[None]).sum(0)          # (n, P), 0..L
    nbins = int(np.clip(n // 20, 5, 20))
    sbc_p = []
    for j in range(P):
        h, _ = np.histogram(ranks[:, j], bins=nbins, range=(0, L + 1))
        sbc_p.append(float(stats.chisquare(h).pvalue))

    try:
        import tarp
        ecp, alpha = tarp.get_tarp_coverage((samples - lo) / width, (truth - lo) / width,
                                            num_alpha_bins=max(5, n // 10), bootstrap=True,
                                            num_bootstrap=100, seed=20261202, norm=False)
        ecp_mean = ecp.mean(0)
        tarp_dev = float(np.max(np.abs(ecp_mean - alpha)))
    except Exception as e:                                     # tarp optional
        print("TARP skipped:", e)
        ecp_mean = alpha = None
        tarp_dev = None

    res = dict(checkpoint=str(ckpt), params=names, K=c["K_MAX"], redshift=c["redshift"],
               n_test=n, n_samples=S, best_validation_nll=c["history"]["best_val"],
               coverage68=cov68.tolist(), coverage95=cov95.tolist(),
               median_width68_prior_fraction=w68.tolist(), rmse_prior_fraction=rmse.tolist(),
               sbc_chi2_pvalue=sbc_p, tarp_max_deviation=tarp_dev,
               samples_outside_prior=out_of_prior.tolist())
    ckpt.with_suffix(".validation.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(ckpt.with_suffix(".validation.npz"), samples=samples.astype(np.float32),
                        truth=truth, test_ids=ids, ranks=ranks,
                        ecp=ecp_mean if ecp_mean is not None else np.array([]),
                        alpha=alpha if alpha is not None else np.array([]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, P + 1, figsize=(3.2 * (P + 1), 9.5), squeeze=False)
    for j, nm in enumerate(names):
        a0 = ax[0, j]
        a0.errorbar(truth[:, j], q[2][:, j], yerr=[q[2][:, j] - q[1][:, j], q[3][:, j] - q[2][:, j]],
                    fmt=".", ms=3, alpha=.4, lw=.6)
        a0.plot([lo[j], lo[j] + width[j]], [lo[j], lo[j] + width[j]], "k--", lw=1)
        a0.set(title=nm, xlabel="truth", ylabel="posterior median ±68%")
        a1 = ax[1, j]
        a1.hist(ranks[:, j], bins=nbins, range=(0, L + 1), color="C1", alpha=.7)
        a1.axhline(n / nbins, color="k", ls="--", lw=1)
        a1.set(title=f"SBC ranks (p={sbc_p[j]:.2f})", xlabel="rank")
        a2 = ax[2, j]
        a2.axis("off")
        a2.text(0, .5, f"cov68 {cov68[j]:.2f}\ncov95 {cov95[j]:.2f}\n"
                       f"width68/prior {w68[j]:.2f}\nrmse/prior {rmse[j]:.2f}", fontsize=11)
    if ecp_mean is not None:
        ax[0, P].plot(alpha, ecp_mean, "C0")
        ax[0, P].plot([0, 1], [0, 1], "k--", lw=1)
        ax[0, P].set(title=f"TARP (max dev {tarp_dev:.3f})", xlabel="credibility", ylabel="coverage")
    else:
        ax[0, P].axis("off")
    ax[1, P].axis("off"); ax[2, P].axis("off")
    fig.suptitle(f"{ckpt.stem}: z={c['redshift']} K={c['K_MAX']} n_test={n}")
    fig.tight_layout()
    fig.savefig(ckpt.with_suffix(".validation.png"), dpi=110)

    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
