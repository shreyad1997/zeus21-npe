"""
Train the Deep Sets + Neural Spline Flow (NSF) model for a given K.

Goal: Learn the posterior distribution of cosmological parameters from
K observations per cosmology, and compare performance across K values.

The script:
1. Loads simulated cosmologies and their observations.
2. Splits cosmologies into training, validation, and test sets.
3. Normalizes the data using training statistics only.
4. Encodes observations using Deep Sets.
5. Trains an NSF to estimate p(theta | observations).
6. Saves the best model and training results.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import zuko



class DeepSetEncoder(nn.Module):
    def __init__(self, d_obs=4, d_phi=128, d_emb=64):
        super().__init__()

        # phi: Independently maps each observation from 4 features to 128 features.
        self.phi = nn.Sequential(
            nn.Linear(d_obs, d_phi), nn.GELU(),
            nn.Linear(d_phi, d_phi), nn.GELU(),
            nn.Linear(d_phi, d_phi),
        )

        # rho: Compresses the aggregated observations into a 64D embedding.
        self.rho = nn.Sequential(
            nn.Linear(d_phi, d_phi), nn.GELU(),
            nn.Linear(d_phi, d_emb),
        )

    def forward(self, x, mask):

        # Encode each observation independently: (batch, K, 4) -> (batch, K, 128).
        h = self.phi(x)

        # Remove contributions from invalid/padded observations.
        h = h * mask.unsqueeze(-1)

        # Count valid observations for each cosmology.
        n = mask.sum(dim=1, keepdim=True).float()

        # Average across K observations: (batch, K, 128) -> (batch, 128).
        # This makes the encoder permutation invariant (order does not matter).
        h = h.sum(dim=1) / n.clamp(min=1)

        # Produce one 64D embedding summarizing the entire cosmology.
        return self.rho(h)



class DeepSetNPE(nn.Module):
    def __init__(self, d_theta=4, d_obs=4, d_phi=128, d_emb=64,
                 n_transforms=6, n_bins=8, hidden_features=(128, 128)):
        super().__init__()

        # Deep Sets summarizes K observations into one fixed-size embedding.
        self.encoder = DeepSetEncoder(d_obs, d_phi, d_emb)

        # Neural Spline Flow learns the conditional posterior distribution.
        # features=4: four cosmological parameters to recover.
        # context=64: conditions the flow on the Deep Sets embedding.
        self.flow = zuko.flows.NSF(
            features=d_theta,
            context=d_emb,
            bins=n_bins,
            transforms=n_transforms,
            hidden_features=list(hidden_features),
        )

    def log_prob(self, theta, obs, mask):

        # Compute log q(theta | observations) using the learned flow.
        return self.flow(self.encoder(obs, mask)).log_prob(theta)

#train test split

def fixed_split(n_fields: int, seed: int, path: str):

    # Reuse an existing split to ensure reproducible comparisons across K.
    if os.path.exists(path):
        z = np.load(path)
        return z["train"], z["val"], z["test"]

    # Randomly shuffle cosmology indices using a fixed seed.
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n_fields)

    # Approximately 80% training, 10% validation, and 10% testing.
    n_test = max(1, round(0.10 * n_fields))
    n_val = max(1, round(0.10 * n_fields))

    test = idx[:n_test]
    val = idx[n_test:n_test + n_val]
    train = idx[n_test + n_val:]

    # Save the indices so future experiments can use the same split.
    np.savez(path, train=train, val=val, test=test)

    return train, val, test



def train(model, theta_train, obs_train, mask_train, theta_val, obs_val, mask_val,
          *, lr, batch_size, max_epochs, patience, seed):

    torch.manual_seed(seed)

    # Adam optimizer updates model weights to minimize the loss.
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Gradually adjusts the learning rate using a cosine schedule.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs
    )

    n_train = len(theta_train)

    # Track the best validation performance and corresponding model weights.
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    no_improve = 0

    train_losses, val_losses = [], []
    started = time.time()

    for epoch in range(max_epochs):

        model.train()

        # Shuffle training cosmologies each epoch.
        perm = torch.randperm(n_train)
        losses = []

        for start in range(0, n_train, batch_size):

            # Select a mini-batch of cosmologies.
            bi = perm[start:start + batch_size]

            # Negative log-likelihood loss:
            # Encourages high probability density at the true cosmological parameters.
            # Lower NLL indicates better fit to the training data.
            loss = -model.log_prob(
                theta_train[bi],
                obs_train[bi],
                mask_train[bi]
            ).mean()

            # Clear previous gradients.
            optimizer.zero_grad()

            # Backpropagation: calculate gradients of the loss.
            loss.backward()

            # Prevent excessively large gradients from destabilizing training.
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)

            # Update the neural network weights.
            optimizer.step()

            losses.append(float(loss.detach()))

        # Update the learning rate after each epoch.
        scheduler.step()

        # Average training loss across all mini-batches.
        train_loss = float(np.mean(losses))

        # Evaluate on unseen validation cosmologies without updating weights.
        model.eval()
        with torch.no_grad():
            val_loss = float(
                -model.log_prob(theta_val, obs_val, mask_val).mean()
            )

        # Record training and validation losses for later comparison.
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Save the model whenever validation loss improves.
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch + 1

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            no_improve = 0

        else:
            no_improve += 1

        # Print progress every 10 epochs (and at the first epoch).
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"epoch={epoch + 1:3d} train={train_loss:.4f} val={val_loss:.4f} "
                f"best={best_val:.4f}@{best_epoch} elapsed={time.time() - started:.0f}s",
                flush=True,
            )

        # Stop training if validation loss does not improve for 'patience' epochs.
        if no_improve >= patience:
            print(f"early stop at epoch {epoch + 1}", flush=True)
            break

    # Restore the weights from the epoch with the lowest validation loss.
    model.load_state_dict(best_state)

    # Return training history and performance metrics.
    return {
        "best_val": best_val,
        "best_epoch": best_epoch,
        "n_epochs": len(train_losses),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "wall_time_s": time.time() - started,
    }


# ============================================================
# 5. MAIN EXPERIMENT SETUP
# ============================================================

def main():

    p = argparse.ArgumentParser()
    p.add_argument("--redshift", type=int, choices=(9, 11, 14), default=9)

    # Dataset containing 10,000 cosmologies with 1,500 observations each.
    p.add_argument(
        "--data",
        required=True
    )

    # K: Number of observations per cosmology (K-scaling experiment).
    p.add_argument("--k", type=int, required=True)

    # Number of cosmologies to use (training-data scaling experiment).
    p.add_argument(
        "--n-fields",
        type=int,
        default=10000,
        help="Number of cosmology fields to use (subset of the 10000-field dataset)."
    )

    # Random seed ensures reproducibility.
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=42,
                   help="Catalogue split seed, independent of network/training seed.")

    # Optional shared split for comparing models across training seeds.
    p.add_argument(
        "--split-file",
        help="Optional fixed train/validation/test split shared across training seeds.",
    )

    # Output directory and CPU thread settings.
    p.add_argument("--out", default="runs/k_sweep")
    p.add_argument("--threads", type=int, default=8)

    # Training hyperparameters.
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)

    # Deep Sets architecture parameters.
    p.add_argument("--d-phi", type=int, default=128)
    p.add_argument("--d-emb", type=int, default=64)

    # Neural Spline Flow architecture parameters.
    p.add_argument("--n-transforms", type=int, default=6)
    p.add_argument("--n-bins", type=int, default=8)
    p.add_argument("--flow-width", type=int, default=128)
    p.add_argument("--flow-layers", type=int, default=2)

    # Maximum training epochs and early stopping patience.
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)

    args = p.parse_args()

    # Check that K and the number of cosmologies are within valid ranges.
    if args.k < 1:
        raise ValueError("K must be positive")

    if not 3 <= args.n_fields <= 10000:
        raise ValueError("n-fields must be between 3 and 10000")

    # Create output directory and initialize random seeds.
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

#loading and organizing data

    # Memory-map the dataset to avoid loading the entire file immediately.
    data = np.load(args.data, mmap_mode="r")

    # Expected: 10,000 cosmologies x 1,500 observations x 8 values.
    if data.ndim != 2 or data.shape[1] != 8 or data.shape[0] % 10000:
        raise ValueError(f"expected 10000 complete catalogues with 8 columns, got {data.shape}")
    available_k = data.shape[0] // 10000
    if args.k > available_k:
        raise ValueError(f"K={args.k} exceeds available catalogue size {available_k}")

    # Reshape into (cosmologies, observations, features).
    rows = data.reshape(10000, available_k, 8)

    # Indices refer directly to catalogue IDs in the saved dataset. Never
    # permute these IDs using the training seed: evaluation uses these same IDs.
    # Smaller datasets use nested subsets, independent of initialization.
    field_order = np.arange(args.n_fields)

    # Extract the four true cosmological parameters for each cosmology.
    # Shape: (n_fields, 4).
    omega = np.asarray(
        rows[field_order, 0, :4],
        dtype=np.float32
    )

    # Extract the first K observations and their four observed features.
    # Shape: (n_fields, K, 4).
    obs = np.asarray(
        rows[field_order, :args.k, 4:],
        dtype=np.float32
    )

    # All selected observations are valid, so the mask contains True values.
    # Shape: (n_fields, K).
    mask = np.ones(
        (args.n_fields, args.k),
        dtype=bool
    )


#validating and splitting data

    if args.split_file:

        # Load a predefined split, useful for comparisons across seeds.
        split = np.load(args.split_file)

        train_idx = split["train"]
        val_idx = split["val"]
        test_idx = split["test"]

        split_path = args.split_file

        used = np.concatenate([train_idx, val_idx, test_idx])

        # Verify that every selected cosmology appears exactly once.
        if len(used) != args.n_fields or len(np.unique(used)) != args.n_fields:
            raise ValueError(
                f"split file must contain each of the {args.n_fields} field indices exactly once"
            )

        if used.min() < 0 or used.max() >= args.n_fields:
            raise ValueError("split file contains an out-of-range field index")

    else:

        # Create/reuse a fixed 80/10/10 split for this n-fields and seed.
        split_path = os.path.join(
            args.out,
            f"split_n{args.n_fields}_seed{args.split_seed}.npz"
        )

        train_idx, val_idx, test_idx = fixed_split(
            args.n_fields,
            args.split_seed,
            split_path
        )


#normalizing observations and parameters

    # Compute means and standard deviations using training fields only.
    # This prevents validation/test data leakage.
    obs_mean = obs[train_idx].reshape(-1, 4).mean(axis=0).astype(np.float32)
    obs_std = obs[train_idx].reshape(-1, 4).std(axis=0).astype(np.float32)

    omega_mean = omega[train_idx].mean(axis=0)
    omega_std = omega[train_idx].std(axis=0)

    # Prevent division by zero if a feature has zero standard deviation.
    obs_std[obs_std == 0] = 1
    omega_std[omega_std == 0] = 1

    # Convert NumPy arrays into contiguous float32 PyTorch tensors.
    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a)).float()

    # Standardization: x_norm = (x - mean) / std.
    # Helps training when different features have very different scales.
    obs_norm = (obs - obs_mean) / obs_std
    omega_norm = (omega - omega_mean) / omega_std

    # Prepare normalized training and validation observations.
    obs_train = tensor(obs_norm[train_idx])
    obs_val = tensor(obs_norm[val_idx])

    # Prepare normalized true cosmological parameters.
    theta_train = tensor(omega_norm[train_idx])
    theta_val = tensor(omega_norm[val_idx])

    # Convert observation masks into PyTorch tensors.
    mask_train = torch.from_numpy(mask[train_idx])
    mask_val = torch.from_numpy(mask[val_idx])

    # Test data is reserved for later posterior evaluation.

    # Print dataset dimensions and split sizes.
    print(
        f"K={args.k} fields={args.n_fields} train={len(train_idx)} val={len(val_idx)} "
        f"test={len(test_idx)} obs={tuple(obs_train.shape)}",
        flush=True,
    )


#initializing deep sets and flow model

    # Save model/training hyperparameters for reproducibility.
    config = {
        "lr": args.lr,
        "batch_size": args.batch_size,
        "d_phi": args.d_phi,
        "d_emb": args.d_emb,
        "n_transforms": args.n_transforms,
        "n_bins": args.n_bins,
        "flow_width": args.flow_width,
        "flow_layers": args.flow_layers,
    }

    # Construct the Deep Sets encoder and conditional normalizing flow.
    model = DeepSetNPE(
        d_phi=args.d_phi,
        d_emb=args.d_emb,
        n_transforms=args.n_transforms,
        n_bins=args.n_bins,
        hidden_features=(args.flow_width,) * args.flow_layers,
    )

#train 

    # Minimize negative log-likelihood and select the best validation epoch.
    history = train(
        model,
        theta_train,
        obs_train,
        mask_train,
        theta_val,
        obs_val,
        mask_val,
        lr=args.lr,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
    )




    # Create a unique checkpoint name for each K, n-fields, and seed.
    checkpoint = os.path.join(
        args.out,
        f"npe_deepset_z{args.redshift}_k{args.k}_n{args.n_fields}_seed{args.seed}.pt"
    )

    # Save trained weights, normalization statistics, splits, and history.
    # These are needed to reconstruct the model for posterior inference.
    torch.save({
        "model_state": model.state_dict(),
        "config": config,
        "K_MAX": args.k,
        "redshift": args.redshift,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "catalogue_indexing": "raw_dataset_ids_v2",
        "data_file": os.path.abspath(args.data),
        "field_order": field_order,
        "train_catalogue_ids": field_order[train_idx],
        "val_catalogue_ids": field_order[val_idx],
        "test_catalogue_ids": field_order[test_idx],
        "split_file": split_path,
        "omega_mean": omega_mean,
        "omega_std": omega_std,
        "obs_mean": obs_mean,
        "obs_std": obs_std,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "history": history,
    }, checkpoint)

    # Create a summary of the experiment and its training performance.
    summary = {
        "checkpoint": checkpoint,
        "K": args.k,
        "redshift": args.redshift,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "catalogue_indexing": "raw_dataset_ids_v2",
        "data_file": os.path.abspath(args.data),
        "split_file": split_path,
        "config": config,
        "n_fields": args.n_fields,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
        **history,
    }

    # Save the summary as JSON for easy comparison across experiments.
    with open(
        os.path.join(
            args.out,
            f"npe_deepset_z{args.redshift}_k{args.k}_n{args.n_fields}_seed{args.seed}.json"
        ),
        "w"
    ) as f:
        json.dump(summary, f, indent=2)

    # Report the saved checkpoint and best validation performance.
    print(
        f"saved={checkpoint} best_val={history['best_val']:.4f} "
        f"epoch={history['best_epoch']}",
        flush=True,
    )



if __name__ == "__main__":
    main()
