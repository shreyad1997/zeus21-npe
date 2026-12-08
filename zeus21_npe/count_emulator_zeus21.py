"""Emulator of the expected number of selected galaxies, lambda_sel(theta), for the zeus21 model.

The count likelihood is then exact Poisson: log L = N log lambda - lambda - log N!.
(The old double-power-law pipeline used a count NPE q(theta | log1p N) instead; here the
dataset stores lambda_sel for every training theta, so emulating it directly is simpler.)

Small MLP on log lambda, inputs scaled to the unit prior box. Uses the same train/val/test
split as train_npe.py.

    python zeus21_npe/count_emulator_zeus21.py --data data/zeus21_v1 --redshift 9 \
        --split runs/split_zeus21_v1_n10000_seed42.npz --out runs
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class CountEmulator(nn.Module):
    def __init__(self, d_theta, width=128, depth=3):
        super().__init__()
        layers, d = [], d_theta
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        self.net = nn.Sequential(*layers, nn.Linear(d, 1))
        self.register_buffer("low", torch.zeros(d_theta))
        self.register_buffer("width_", torch.ones(d_theta))
        self.register_buffer("y_mean", torch.zeros(()))
        self.register_buffer("y_std", torch.ones(()))

    def log_lam(self, theta):
        u = (theta - self.low) / self.width_
        return self.net(u).squeeze(-1) * self.y_std + self.y_mean

    def log_likelihood(self, theta, n):
        """Poisson log-likelihood of count n, dropping the theta-independent log n!."""
        ll = self.log_lam(theta)
        return n * ll - ll.exp()


def load(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    m = CountEmulator(len(c["param_names"]), c["width"], c["depth"])
    m.load_state_dict(c["state"])
    m.eval()
    return m, c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--redshift", type=int, default=9)
    p.add_argument("--split", required=True, help="split .npz written by train_npe.py")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=3000)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=3)
    a = p.parse_args()
    torch.manual_seed(0)

    data = Path(a.data)
    meta = json.loads((data / "meta.json").read_text())
    iz = meta["redshifts"].index(a.redshift)
    ids = np.flatnonzero(np.load(data / "done.npy") == 1)
    theta = np.load(data / "theta.npy")[ids].astype(np.float32)
    y = np.log(np.load(data / "lam_sel.npy")[ids, iz]).astype(np.float32)
    s = np.load(a.split)
    tr, va, te = s["train"], s["val"], s["test"]

    m = CountEmulator(theta.shape[1], a.width, a.depth)
    m.low.copy_(torch.tensor(meta["prior_low"], dtype=torch.float32))
    m.width_.copy_(torch.tensor(np.subtract(meta["prior_high"], meta["prior_low"]), dtype=torch.float32))
    m.y_mean.fill_(float(y[tr].mean())); m.y_std.fill_(float(y[tr].std()))
    T = lambda x: torch.tensor(x)
    Xtr, Ytr, Xva, Yva = T(theta[tr]), T(y[tr]), T(theta[va]), T(y[va])

    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best, best_state = np.inf, None
    for ep in range(a.epochs):
        m.train()
        perm = torch.randperm(len(Xtr))
        for b in range(0, len(Xtr), 512):
            i = perm[b:b + 512]
            loss = ((m.log_lam(Xtr[i]) - Ytr[i])**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        m.eval()
        with torch.no_grad():
            v = float(((m.log_lam(Xva) - Yva)**2).mean())
        if v < best:
            best, best_state = v, {k: t.clone() for k, t in m.state_dict().items()}
        if (ep + 1) % 500 == 0:
            print(f"epoch {ep + 1} val rms(log lambda) = {np.sqrt(v):.4f}  best {np.sqrt(best):.4f}", flush=True)
    m.load_state_dict(best_state)

    with torch.no_grad():
        err = (m.log_lam(T(theta[te])) - T(y[te])).numpy()
    lam_te = np.exp(y[te])
    # Compare emulator error with the Poisson scatter it must be small against: 1/sqrt(lambda).
    ratio = np.abs(err) * np.sqrt(lam_te)
    res = dict(redshift=a.redshift, n_test=len(te), rms_frac_error=float(np.sqrt((err**2).mean())),
               median_abs_frac_error=float(np.median(np.abs(err))),
               p95_abs_frac_error=float(np.percentile(np.abs(err), 95)),
               median_error_over_poisson=float(np.median(ratio)),
               p95_error_over_poisson=float(np.percentile(ratio, 95)),
               note="errors are in log lambda (fractional); error_over_poisson = |dlog lambda| * sqrt(lambda)")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    path = out / f"count_emulator_z{a.redshift}.pt"
    torch.save(dict(state=m.state_dict(), param_names=meta["param_names"], width=a.width,
                    depth=a.depth, redshift=a.redshift, data_dir=str(data.resolve()), test=res), path)
    path.with_suffix(".json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
