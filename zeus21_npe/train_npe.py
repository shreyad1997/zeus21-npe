"""Train the Deep Sets + NSF posterior estimator on any parameter set.

Generalizes run_npe_deepset_k.py (hard-wired to the 4 double-power-law parameters)
to datasets written by mkdata_zeus21.py. The parameter names and prior come from the
dataset's meta.json. The architecture and training loop are imported unchanged from
run_npe_deepset_k.py.

Example (from the repo root):
    python zeus21_npe/train_npe.py --data data/zeus21_v1 --redshift 9 --k 500 --seed 42
    # marginal posterior of a subset only:
    python zeus21_npe/train_npe.py ... --params sigma8 Omega_m
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from run_npe_deepset_k import fixed_split, train  # noqa: E402
from npe_models import build_model  # noqa: E402


def load_dataset(data, redshift, k, n_fields=None):
    """-> meta, ids (dataset row ids of finished catalogues), theta (n, P), obs (n, k, 4)."""
    data = Path(data)
    meta = json.loads((data / "meta.json").read_text())
    if redshift not in meta["redshifts"]:
        raise ValueError(f"dataset has redshifts {meta['redshifts']}, not {redshift}")
    if k > meta["k"]:
        raise ValueError(f"K={k} exceeds catalogue size {meta['k']}")
    done = np.load(data / "done.npy")
    ids = np.flatnonzero(done == 1)
    if n_fields is not None:
        if n_fields > len(ids):
            raise ValueError(f"only {len(ids)} finished catalogues, asked for {n_fields}")
        ids = ids[:n_fields]          # nested subsets: independent of any seed
    theta = np.load(data / "theta.npy", mmap_mode="r")[ids].astype(np.float32)
    obs = np.asarray(np.load(data / f"obs_z{redshift}.npy", mmap_mode="r")[ids, :k], dtype=np.float32)
    return meta, ids, theta, obs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="dataset directory from mkdata_zeus21.py")
    p.add_argument("--redshift", type=int, default=9, choices=(9, 11, 14))
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--n-fields", type=int, help="use the first n finished catalogues (default: all)")
    p.add_argument("--params", nargs="+", help="subset of parameters to infer (default: all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--out", default=str(paths.RUNS / "train"))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--d-phi", type=int, default=128)
    p.add_argument("--d-emb", type=int, default=64)
    p.add_argument("--n-transforms", type=int, default=6)
    p.add_argument("--n-bins", type=int, default=8)
    p.add_argument("--flow-width", type=int, default=128)
    p.add_argument("--flow-layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--pooling", default="mean", choices=("mean", "meanmax", "attn"))
    p.add_argument("--bright", type=int, default=0, help="number of bright-end M_obs quantiles fed to rho")
    p.add_argument("--tag", default="", help="suffix for the checkpoint name")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    meta, ids, theta, obs = load_dataset(a.data, a.redshift, a.k, a.n_fields)
    names = list(meta["param_names"])
    cols = [names.index(q) for q in a.params] if a.params else list(range(len(names)))
    names = [names[c] for c in cols]
    theta = theta[:, cols]
    prior_low = np.array(meta["prior_low"])[cols]
    prior_high = np.array(meta["prior_high"])[cols]

    # Split positions 0..n-1 of `ids`; saved so every K / seed / parameter subset shares it.
    tag = Path(a.data).name
    split_path = os.path.join(a.out, f"split_{tag}_n{len(ids)}_seed{a.split_seed}.npz")
    tr, va, te = fixed_split(len(ids), a.split_seed, split_path)

    obs_mean = obs[tr].reshape(-1, 4).mean(0).astype(np.float32)
    obs_std = obs[tr].reshape(-1, 4).std(0).astype(np.float32)
    th_mean, th_std = theta[tr].mean(0), theta[tr].std(0)
    obs_std[obs_std == 0] = 1
    th_std[th_std == 0] = 1

    def T(x):
        return torch.from_numpy(np.ascontiguousarray(x)).float()

    obs_n, th_n = (obs - obs_mean) / obs_std, (theta - th_mean) / th_std
    mask = torch.ones(obs.shape[:2], dtype=torch.bool)
    print(f"z={a.redshift} K={a.k} params={names} fields={len(ids)} "
          f"train={len(tr)} val={len(va)} test={len(te)}", flush=True)

    config = dict(lr=a.lr, batch_size=a.batch_size, d_phi=a.d_phi, d_emb=a.d_emb,
                  n_transforms=a.n_transforms, n_bins=a.n_bins, flow_width=a.flow_width,
                  flow_layers=a.flow_layers, pooling=a.pooling, bright=a.bright)
    model = build_model(len(names), config)
    history = train(model, T(th_n[tr]), T(obs_n[tr]), mask[tr], T(th_n[va]), T(obs_n[va]), mask[va],
                    lr=a.lr, batch_size=a.batch_size, max_epochs=a.epochs,
                    patience=a.patience, seed=a.seed)

    sub = "" if not a.params else "_" + "-".join(names)
    var = (f"_{a.tag}" if a.tag else "")
    stem = f"npe_{tag}_z{a.redshift}_k{a.k}_n{len(ids)}{sub}{var}_seed{a.seed}"
    ckpt = os.path.join(a.out, stem + ".pt")
    torch.save(dict(
        model_state=model.state_dict(), config=config, K_MAX=a.k, redshift=a.redshift,
        seed=a.seed, split_seed=a.split_seed, data_dir=os.path.abspath(a.data),
        param_names=names, param_cols=cols, prior_low=prior_low, prior_high=prior_high,
        train_ids=ids[tr], val_ids=ids[va], test_ids=ids[te], split_file=split_path,
        omega_mean=th_mean, omega_std=th_std, obs_mean=obs_mean, obs_std=obs_std,
        history=history), ckpt)
    summary = dict(checkpoint=ckpt, K=a.k, redshift=a.redshift, seed=a.seed, params=names,
                   data_dir=os.path.abspath(a.data), config=config, n_fields=len(ids),
                   n_train=len(tr), n_val=len(va), n_test=len(te), **history)
    Path(ckpt).with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"saved={ckpt} best_val={history['best_val']:.4f} epoch={history['best_epoch']}", flush=True)


if __name__ == "__main__":
    main()
