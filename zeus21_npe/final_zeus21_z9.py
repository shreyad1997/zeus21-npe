"""Final z ≈ 9 results with σ_UV treated as a nuisance parameter.

σ_UV stays in the model and the NPE (it is sampled from its prior in the simulations and inferred
jointly), but it is marginalized out of everything reported: calibration (coverage, TARP) and the
mock-field posteriors are computed for (σ8, Ω_m, log ε*, α*) only.

    python zeus21_npe/final_zeus21_z9.py calib --ckpts models/npe_..._bright9_seed{42,43,44}.pt
    python zeus21_npe/final_zeus21_z9.py mock --inference runs/inference_k800_bright9_ens
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(HERE))
import paths  # noqa: E402
import zeus21_fm as ZF  # noqa: E402

KEEP = [0, 1, 2, 3]                       # σ8, Ω_m, log ε*, α*  (σ_UV = 4 marginalized)
LABELS = [r"$\sigma_8$", r"$\Omega_m$", r"$\log_{10}\epsilon_*$", r"$\alpha_*$"]
LO, HI = ZF.PRIOR_LOW[KEEP], ZF.PRIOR_HIGH[KEEP]


def calib(ckpts):
    import tarp
    rows = []
    for ck in ckpts:
        z = np.load(Path(ck).with_suffix(".validation.npz"))
        s, t = z["samples"][..., KEEP], z["truth"][:, KEEP]          # (S, n, 4), (n, 4)
        n = t.shape[0]
        w = HI - LO
        q = lambda a: np.quantile(s, a, axis=0)
        cov68 = ((t >= q(.16)) & (t <= q(.84))).mean(0)
        cov95 = ((t >= q(.025)) & (t <= q(.975))).mean(0)
        w68 = np.median((q(.84) - q(.16)) / w, axis=0)
        ecp, alpha = tarp.get_tarp_coverage((s - LO) / w, (t - LO) / w, num_alpha_bins=max(5, n // 10),
                                            bootstrap=True, num_bootstrap=100, seed=20261202, norm=False)
        dev = float(np.max(np.abs(ecp.mean(0) - alpha)))
        r = dict(checkpoint=Path(ck).name, coverage68=cov68.round(3).tolist(), coverage95=cov95.round(3).tolist(),
                 width68_prior=w68.round(3).tolist(), tarp_max_deviation_4param=round(dev, 4))
        rows.append(r)
        print(json.dumps(r))
    return rows


def mock(inf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.lines as ml
    import corner
    mz = np.load(inf / "mock_z9.npz")
    truth = np.asarray(mz["theta_true"])[KEEP]
    out, fig = {}, None
    for mode, col, name in (("count", "C2", "counts only"), ("shape", "C0", "shape only (Deep Sets NPE)"),
                            ("joint", "k", "shape + counts")):
        s = np.load(inf / f"npe_{mode}.npy").reshape(-1, 5)[:, KEEP]
        p = np.percentile(s, [16, 50, 84], axis=0)
        out[mode] = {ZF.PARAM_NAMES[i]: dict(median=float(p[1, j]), sigma68=float((p[2, j] - p[0, j]) / 2),
                                             truth=float(truth[j]),
                                             pull=float((p[1, j] - truth[j]) / ((p[2, j] - p[0, j]) / 2)))
                     for j, i in enumerate(KEEP)}
        fig = corner.corner(s, fig=fig, color=col, labels=LABELS, range=list(zip(LO, HI)), bins=30, smooth=1,
                            levels=(.68, .95), plot_datapoints=False, plot_density=False,
                            truths=truth, truth_color="r", hist_kwargs=dict(density=True))
    fig.legend([ml.Line2D([], [], color=c) for c in ("C2", "C0", "k")],
               ["counts only", "shape only (Deep Sets NPE)", "shape + counts"], loc="upper right")
    fig.suptitle(r"z ≈ 9 mock, $\sigma_{UV}$ marginalized")
    fig.savefig(inf / "corner_final_4param.png", dpi=120)
    for mode, d in out.items():
        print(mode, "  ".join(f"{k} {v['median']:.3f}±{v['sigma68']:.3f} (pull {v['pull']:+.2f})" for k, v in d.items()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["calib", "mock"])
    ap.add_argument("--ckpts", nargs="+")
    ap.add_argument("--inference")
    ap.add_argument("--out", default=str(paths.RUNS / "final_4param.json"))
    a = ap.parse_args()
    path = Path(a.out)
    res = json.loads(path.read_text()) if path.exists() else {}
    if a.step == "calib":
        res["calibration"] = calib(a.ckpts)
    else:
        res["mock"] = mock(Path(a.inference))
        res["mock_dir"] = a.inference
    res["note"] = "sigmaUV inferred jointly but marginalized out of every reported quantity"
    path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
