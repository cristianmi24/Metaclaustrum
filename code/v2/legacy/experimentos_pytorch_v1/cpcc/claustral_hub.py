"""Meta-Level Claustral Hub: Recurrent Variational Autoencoder (Eqs. 7-8).

The hub is structurally blind to the environmental input x_0 (paper Sec. 3.2):
it receives ONLY the unified cortical frustration vector S_L6(t) compiled by
the virtual L6 Car3 sensors (Eq. 1), compressed into a K=3 dimensional latent
space z_meta (Sec. 2.2: the first three SVD components of the Allen claustral
connectivity tensor carry 87.4% of the structural variance).

    q(z_meta | S_L6) = N(z_meta; mu_m(S_L6), Sigma_m(S_L6))          (Eq. 7)
    D_E(t) = D_KL( q(z_meta(t) | S_L6) || p(z_meta) ),  p = N(0, I)  (Eq. 8)

The reparameterization trick performs REAL stochastic sampling:
    z = mu + exp(0.5 * logvar) * eps,   eps ~ N(0, I)
The KL of Eq. 8 is computed in closed form for diagonal Gaussians.

TODO(paper): encoder architecture (we use a GRU), hidden sizes, decoder and
training objective (beta of the ELBO) are unspecified in the paper.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from cpcc.config import CPCCConfig


class ClaustralHub(nn.Module):
    """R-VAE bottleneck representing the claustrum (Eqs. 7-8)."""

    def __init__(self, config: CPCCConfig) -> None:
        super().__init__()
        self.config = config
        self.K = config.K_latent
        self.Z = config.n_zones
        input_dim = config.L  # S_L6 has one sensor value per cortical layer
        # TODO(paper): hidden size unspecified; scaled by mode.
        hidden = 64 if config.mode == "small" else 512

        # Zonal input: S_L6 (L) + per-zone pooled frustration (Z). Each zone's
        # pooled signal drives its own metacognitive head (zonal extension).
        self.zone_ranges = config.zone_layer_ranges

        # Encoder: recurrent ingestion of the S_L6 time series (Eq. 7),
        # augmented with per-zone pooled frustration signals.
        self.encoder = nn.GRU(input_size=input_dim + self.Z, hidden_size=hidden, batch_first=True)
        self.mu_head = nn.Linear(hidden, self.K)
        self.logvar_head = nn.Linear(hidden, self.K)
        # Zonal heads (original extension): one mu/logvar triplet per zone.
        self.mu_zones = nn.Linear(hidden, self.Z * self.K)
        self.logvar_zones = nn.Linear(hidden, self.Z * self.K)
        # Input conditioning (TODO(paper)): log1p compresses the wide dynamic
        # range of raw error-energy signals S_L6.
        self.log_input = config.hub_log_input

        # Decoder: reconstruction of S_L6 for ELBO training only (not used
        # during governance; TODO(paper): decoder unspecified).
        self.decoder = nn.Sequential(
            nn.Linear(self.K, hidden),
            nn.GELU(),
            nn.Linear(hidden, input_dim),
        )

    def _zone_pool(self, s_l6_seq: torch.Tensor) -> torch.Tensor:
        """Pool S_L6 per claustral zone: (B, W, L) -> (B, W, Z)."""
        pools = []
        for a, b in self.zone_ranges:
            pools.append(s_l6_seq[:, :, a : b + 1].mean(dim=-1, keepdim=True))
        return torch.cat(pools, dim=-1)

    def forward(self, s_l6_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode a window of sensor vectors into the claustral latent space.

        Parameters
        ----------
        s_l6_seq:
            (B, W, L) sliding window of S_L6 vectors (W = window length).

        Returns
        -------
        dict with keys:
            "mu", "logvar": Eq. 7 posterior parameters, shape (B, K).
            "z": reparameterized sample (B, K).
            "DE": Epistemic Disharmony Metric of Eq. 8, shape (B,)
                (= mean over zones when zonal heads are active).
            "DE_zones": per-zone disharmony, shape (B, Z) (zonal extension).
            "recon": decoder reconstruction of the last S_L6 in the window.
        """
        x = torch.log1p(s_l6_seq.clamp_min(0.0)) if self.log_input else s_l6_seq
        _, h_n = self.encoder(torch.cat([x, self._zone_pool(s_l6_seq)], dim=-1))
        h = h_n[-1]  # (B, hidden)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h).clamp(-8.0, 8.0)
        z = self.reparameterize(mu, logvar)
        de = self.kl_standard_normal(mu, logvar)

        # Zonal disharmony (original extension): per-zone heads -> per-zone KL.
        mu_z = self.mu_zones(h).view(-1, self.Z, self.K)
        logvar_z = self.logvar_zones(h).view(-1, self.Z, self.K).clamp(-8.0, 8.0)
        de_zones = self.kl_standard_normal(mu_z.view(-1, self.K), logvar_z.view(-1, self.K)).view(-1, self.Z)
        de = de_zones.mean(dim=-1)

        recon = self.decoder(z)
        return {
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "DE": de,
            "DE_zones": de_zones,
            "recon": recon,
        }

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Real stochastic reparameterization: z = mu + sigma * eps."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)  # true sampling, not the mean
        return mu + std * eps

    @staticmethod
    def kl_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Analytic KL(q || N(0, I)) for diagonal Gaussians — Eq. 8.

        D_KL = -1/2 * sum_k [1 + logvar_k - mu_k^2 - exp(logvar_k)]
        """
        return -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1)

    def elbo_loss(
        self, s_l6_seq: torch.Tensor, beta: float = 1.0
    ) -> dict[str, torch.Tensor]:
        """Training objective of the hub (TODO(paper): beta weighting is an
        engineering choice; beta=1 recovers the standard ELBO).

        loss = recon_MSE(S_L6) + beta * D_E   (D_E of Eq. 8 doubles as the
        KL term of the ELBO and as the governance signal).
        """
        out = self.forward(s_l6_seq)
        target = s_l6_seq[:, -1, :]
        if self.log_input:
            target = torch.log1p(target.clamp_min(0.0))
        recon_mse = ((out["recon"] - target) ** 2).mean()
        return {
            "loss": recon_mse + beta * out["DE"].mean(),
            "recon_mse": recon_mse,
            "DE": out["DE"],
        }
