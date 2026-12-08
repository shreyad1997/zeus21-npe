"""Generate zeus21 training catalogues for the Deep Sets NPE.

For each of N prior draws theta (see zeus21_fm.PARAM_NAMES / PRIOR), run zeus21 once and
draw a K-galaxy selected catalogue in every requested redshift window, all from the same
theta. Resumable: rerun the same command to continue.

Output directory:
    theta.npy          (N, P)        parameters
    obs_z{z}.npy       (N, K, 4)     [z_obs, M_obs, sigma_z, sigma_M], float32
    lam_sel.npy        (N, n_z)      expected number of selected galaxies per window
    done.npy           (N,)          1 = finished, -1 = failed, 0 = not yet run
    meta.json                        parameter names, priors, fixed values, settings

Example (from the repo root):
    python zeus21_npe/mkdata_zeus21.py --out data/zeus21_v1 --n 10000 --k 1000 --workers 10
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # one core per worker; set before zeus21 loads

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zeus21_fm as ZF  # noqa: E402


def _simulate(args):
    i, theta, redshifts, k, seed = args
    try:
        lam, dl_pc = ZF.expected_counts(theta)
        obs, lam_sel = [], []
        for z in redshifts:
            rng = np.random.default_rng(np.random.SeedSequence([seed, i, z]))
            o, ls, _ = ZF.selected_catalogue(lam, dl_pc, ZF.Z_CENTERS[z], k, rng)
            obs.append(o.astype(np.float32)); lam_sel.append(ls)
        return i, obs, lam_sel, None
    except Exception:
        return i, None, None, traceback.format_exc(limit=3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--k", type=int, default=1000, help="galaxies per catalogue (max K for training)")
    p.add_argument("--redshifts", type=int, nargs="+", default=[9], choices=[9, 11, 14])
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--seed", type=int, default=20261202)
    a = p.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    meta = dict(param_names=list(ZF.PARAM_NAMES), prior_low=ZF.PRIOR_LOW.tolist(),
                prior_high=ZF.PRIOR_HIGH.tolist(), fixed=ZF.FIXED, n=a.n, k=a.k,
                redshifts=a.redshifts, seed=a.seed, columns=["z_obs", "M_obs", "sigma_z", "sigma_M"],
                model="zeus21 UVLF, fm grid/selection, per-cosmology volume and distance; "
                      "exact cell-envelope rejection conditional on detection")
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        old.pop("status", None)
        if old != json.loads(json.dumps(meta)):
            raise SystemExit(f"{out} holds a dataset with different settings; use a new --out")
    else:
        meta_path.write_text(json.dumps(meta, indent=2))

    P, nz = len(ZF.PARAM_NAMES), len(a.redshifts)
    mode = "r+" if (out / "theta.npy").exists() else "w+"
    theta = np.lib.format.open_memmap(out / "theta.npy", mode=mode, dtype="float64", shape=(a.n, P))
    obs = {z: np.lib.format.open_memmap(out / f"obs_z{z}.npy", mode=mode, dtype="float32",
                                        shape=(a.n, a.k, 4)) for z in a.redshifts}
    lam_sel = np.lib.format.open_memmap(out / "lam_sel.npy", mode=mode, dtype="float64", shape=(a.n, nz))
    done = np.lib.format.open_memmap(out / "done.npy", mode=mode, dtype="int8", shape=(a.n,))
    if mode == "w+":
        theta[:] = ZF.sample_prior(a.n, np.random.default_rng(a.seed))
        done[:] = 0
        theta.flush(); done.flush()

    todo = np.flatnonzero(done == 0)
    print(f"{len(todo)} of {a.n} catalogues to run, {a.workers} workers, redshifts {a.redshifts}", flush=True)
    ZF._s8_at_default_As(0.3)   # build the sigma8(Omega_m) cache once, before workers start

    jobs = [(int(i), theta[i].copy(), a.redshifts, a.k, a.seed) for i in todo]
    t0, n_done, n_fail = time.time(), 0, 0
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, o, ls, err in pool.imap_unordered(_simulate, jobs, chunksize=1):
            if err is None:
                for z, oz in zip(a.redshifts, o):
                    obs[z][i] = oz
                lam_sel[i] = ls
                done[i] = 1
                n_done += 1
            else:
                done[i] = -1
                n_fail += 1
                print(f"FAILED {i} theta={theta[i].round(3).tolist()}\n{err}", flush=True)
            if (n_done + n_fail) % 50 == 0 or n_done + n_fail == len(todo):
                for arr in (*obs.values(), lam_sel, done):
                    arr.flush()
                rate = (time.time() - t0) / (n_done + n_fail)
                left = (len(todo) - n_done - n_fail) * rate
                print(f"{n_done + n_fail}/{len(todo)} done ({n_fail} failed), "
                      f"{rate:.2f} s/catalogue, ~{left / 60:.0f} min left", flush=True)

    meta["status"] = dict(complete=int((done == 1).sum()), failed=int((done == -1).sum()))
    meta_path.write_text(json.dumps(meta, indent=2))
    print("finished", meta["status"], flush=True)


if __name__ == "__main__":
    main()
