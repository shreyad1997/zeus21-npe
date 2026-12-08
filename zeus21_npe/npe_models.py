"""Deep Sets encoder variants for the zeus21 NPE (σ_UV information test).

pooling="mean" with bright=0 is identical to DeepSetEncoder in run_npe_deepset_k.py
(same parameter names, so old checkpoints load into it). Variants:

  mean      average of phi over galaxies (original)
  meanmax   [mean, max] of phi: max can single out the rarest, brightest galaxy
  attn      pooling by multi-head attention (PMA, Lee et al. 2019): learned queries
            attend over the galaxies, so a few informative ones can get large weight

bright > 0 additionally feeds rho fixed order statistics of the observed magnitude
(the brightest-end quantiles of M_obs, in normalized units). σ_UV mainly changes the
bright tail of the UV luminosity function, and the mean of phi has to spend capacity
learning tail fractions; these give the tail to rho directly.
"""
import torch
import torch.nn as nn
import zuko

# Quantiles of M_obs given to rho when bright > 0 (low = bright end).
BRIGHT_Q = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5)


class SetEncoder(nn.Module):
    def __init__(self, d_obs=4, d_phi=128, d_emb=64, pooling="mean", bright=0,
                 n_seeds=4, n_heads=4):
        super().__init__()
        self.pooling, self.bright = pooling, bright
        self.phi = nn.Sequential(
            nn.Linear(d_obs, d_phi), nn.GELU(),
            nn.Linear(d_phi, d_phi), nn.GELU(),
            nn.Linear(d_phi, d_phi),
        )
        if pooling == "mean":
            d_pool = d_phi
        elif pooling == "meanmax":
            d_pool = 2 * d_phi
        elif pooling == "attn":
            self.seeds = nn.Parameter(torch.randn(n_seeds, d_phi) / d_phi**0.5)
            self.attn = nn.MultiheadAttention(d_phi, n_heads, batch_first=True)
            self.norm = nn.LayerNorm(d_phi)
            d_pool = d_phi + n_seeds * d_phi      # keep the mean as well
        else:
            raise ValueError(pooling)
        if bright:
            self.register_buffer("q", torch.tensor(BRIGHT_Q[:bright]))
        d_in = d_pool + bright
        self.rho = nn.Sequential(
            nn.Linear(d_in, d_phi), nn.GELU(),
            nn.Linear(d_phi, d_emb),
        )

    def forward(self, x, mask):
        h = self.phi(x)
        m = mask.unsqueeze(-1)
        n = mask.sum(dim=1, keepdim=True).float().clamp(min=1)
        mean = (h * m).sum(dim=1) / n
        if self.pooling == "mean":
            parts = [mean]
        elif self.pooling == "meanmax":
            parts = [mean, h.masked_fill(~m, float("-inf")).amax(dim=1)]
        else:
            q = self.seeds.unsqueeze(0).expand(len(x), -1, -1)
            a, _ = self.attn(q, h, h, key_padding_mask=~mask, need_weights=False)
            parts = [mean, self.norm(a).flatten(1)]
        if self.bright:
            # Padded entries pushed to +inf (faint end) so they never enter the bright quantiles.
            M = x[..., 1].masked_fill(~mask, float("inf")).sort(dim=1).values
            idx = (self.q[None, :] * (n - 1)).round().long()
            parts.append(M.gather(1, idx))
        return self.rho(torch.cat(parts, dim=-1))


class SetNPE(nn.Module):
    def __init__(self, d_theta, d_obs=4, d_phi=128, d_emb=64, n_transforms=6, n_bins=8,
                 hidden_features=(128, 128), pooling="mean", bright=0):
        super().__init__()
        self.encoder = SetEncoder(d_obs, d_phi, d_emb, pooling, bright)
        self.flow = zuko.flows.NSF(features=d_theta, context=d_emb, bins=n_bins,
                                   transforms=n_transforms, hidden_features=list(hidden_features))

    def log_prob(self, theta, obs, mask):
        return self.flow(self.encoder(obs, mask)).log_prob(theta)


def build_model(d_theta, cf):
    """Model from a train_npe.py config dict (configs without pooling/bright = original)."""
    return SetNPE(d_theta=d_theta, d_phi=cf["d_phi"], d_emb=cf["d_emb"],
                  n_transforms=cf["n_transforms"], n_bins=cf["n_bins"],
                  hidden_features=(cf["flow_width"],) * cf["flow_layers"],
                  pooling=cf.get("pooling", "mean"), bright=cf.get("bright", 0))
