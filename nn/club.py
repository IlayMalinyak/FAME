"""CLUB — Contrastive Log-ratio Upper Bound of mutual information (Cheng et al., ICML 2020).

Used here as a *label-targeted factorization* penalty: minimize I(z_phys ; sector) and
I(z_inst ; physics_param) so each causal branch is un-predictive of the WRONG label. This is
the stable, bounded replacement for "a second wrong-label head trained by gradient ascent"
(cross-entropy / MSE are unbounded above, so naive ascent is degenerate). CLUB instead:

    I(x; y) <= E_p(x,y)[log q(y|x)] - E_p(x)p(y)[log q(y|x)]                 (upper bound)

with a variational q(y|x). The encoder MINIMIZES this bound (`mi_est`); q is trained by MLE
(`learning_loss`, a SEPARATE optimizer step with x detached). See `nn/modules_hybrid.py`
SMILEEstimator for the MI *lower* bound used elsewhere for MAXimizing MI — CLUB is the opposite.

Two variants:
  * CLUBGaussian    — continuous label (physics params Prot/logg/Tmag); NaN-masked per label.
  * CLUBCategorical — discrete label (sector class id).

Everything runs in fp32 internally (this trainer is bf16 and the multiplicative-decoder model
is bf16-fragile); callers may pass bf16 tensors.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CLUBGaussian(nn.Module):
    """CLUB with a diagonal-Gaussian variational q(y|z) for a CONTINUOUS label y [B, dim_y].

    NaN entries in y are masked (physics labels have partial coverage). log-variance is
    tanh-bounded for numerical stability. The additive const / -0.5*logvar terms cancel in
    the (positive - negative) MI estimate, so `mi_est` keeps only the quadratic part.
    """

    def __init__(self, dim_z, dim_y, hidden=256):
        super().__init__()
        self.p_mu = nn.Sequential(
            nn.Linear(dim_z, hidden), nn.ReLU(),
            nn.Linear(hidden, dim_y),
        )
        self.p_logvar = nn.Sequential(
            nn.Linear(dim_z, hidden), nn.ReLU(),
            nn.Linear(hidden, dim_y), nn.Tanh(),   # logvar in [-1, 1] -> var in [0.37, 2.72]
        )

    def _mu_logvar(self, z):
        return self.p_mu(z), self.p_logvar(z)

    def loglikeli(self, z, y):
        """Mean Gaussian log-likelihood over VALID (non-NaN) entries — the q-training MLE target."""
        z = z.float()
        y = y.float()
        mu, logvar = self._mu_logvar(z)
        valid = ~torch.isnan(y)
        y0 = torch.where(valid, y, torch.zeros_like(y))
        ll = -0.5 * (logvar + (mu - y0) ** 2 / logvar.exp())   # [B, dim_y]
        ll = ll * valid.float()
        return ll.sum() / valid.float().sum().clamp(min=1.0)

    def learning_loss(self, z, y):
        """Negative log-likelihood — minimize to train q (call with z detached)."""
        return -self.loglikeli(z, y)

    def mi_est(self, z, y):
        """CLUB MI upper-bound estimate I(z; y). Minimize w.r.t. the encoder (z)."""
        z = z.float()
        y = y.float()
        mu, logvar = self._mu_logvar(z)
        var = logvar.exp()
        valid = ~torch.isnan(y)
        y0 = torch.where(valid, y, torch.zeros_like(y))
        # positive: log q(y_i | z_i)  (quadratic part only; const/logvar cancel below)
        pos = -0.5 * (mu - y0) ** 2 / var                      # [B, dim_y]
        # negative: log q(y_j | z_i), j = random in-batch permutation (marginal p(y))
        idx = torch.randperm(z.size(0), device=z.device)
        yneg = y0[idx]
        vneg = valid[idx]
        neg = -0.5 * (mu - yneg) ** 2 / var
        pos = (pos * valid.float()).sum() / valid.float().sum().clamp(min=1.0)
        neg = (neg * vneg.float()).sum() / vneg.float().sum().clamp(min=1.0)
        return (pos - neg).clamp(min=0.0)                      # MI >= 0


class CLUBCategorical(nn.Module):
    """CLUB with a softmax classifier variational q(y|z) for a DISCRETE label y [B] (long)."""

    def __init__(self, dim_z, num_classes, hidden=256):
        super().__init__()
        self.q = nn.Sequential(
            nn.Linear(dim_z, hidden), nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def loglikeli(self, z, y):
        z = z.float()
        logp = F.log_softmax(self.q(z), dim=-1)                # [B, K]
        return logp.gather(1, y.long().view(-1, 1)).squeeze(1).mean()

    def learning_loss(self, z, y):
        """Negative log-likelihood (= cross-entropy) — minimize to train q (z detached)."""
        return -self.loglikeli(z, y)

    def mi_est(self, z, y):
        z = z.float()
        logp = F.log_softmax(self.q(z), dim=-1)                # [B, K]
        y = y.long().view(-1, 1)
        pos = logp.gather(1, y).squeeze(1)                     # log q(y_i | z_i)
        idx = torch.randperm(z.size(0), device=z.device)
        neg = logp.gather(1, y[idx]).squeeze(1)               # log q(y_j | z_i)
        return (pos.mean() - neg.mean()).clamp(min=0.0)


if __name__ == '__main__':
    # Sanity: MI ~ 0 when y is independent of z; MI > 0 when y depends on z.
    torch.manual_seed(0)
    B, Dz = 4096, 32

    def _train_est(est, z, y, steps=300):
        opt = torch.optim.Adam(est.parameters(), lr=1e-3)
        for _ in range(steps):
            opt.zero_grad()
            est.learning_loss(z.detach(), y).backward()
            opt.step()
        return est.mi_est(z, y).item()

    z = torch.randn(B, Dz)
    # --- Gaussian ---
    y_indep = torch.randn(B, 2)
    y_dep = torch.stack([z[:, 0] * 1.5, z[:, 1] * 1.5], dim=1) + 0.1 * torch.randn(B, 2)
    mi_i = _train_est(CLUBGaussian(Dz, 2, 128), z, y_indep)
    mi_d = _train_est(CLUBGaussian(Dz, 2, 128), z, y_dep)
    print(f"[CLUBGaussian]    independent MI={mi_i:.4f}   dependent MI={mi_d:.4f}")
    assert mi_d > mi_i + 0.2, "Gaussian CLUB failed to separate dependent from independent"
    # NaN masking works
    y_nan = y_dep.clone(); y_nan[::2, 0] = float('nan')
    _ = CLUBGaussian(Dz, 2, 128).mi_est(z, y_nan); print("[CLUBGaussian]    NaN-masked mi_est OK")
    # --- Categorical ---
    yc_indep = torch.randint(0, 10, (B,))
    yc_dep = (z[:, 0] > 0).long() + 2 * (z[:, 1] > 0).long()   # depends on z
    mci_i = _train_est(CLUBCategorical(Dz, 10, 128), z, yc_indep)
    mci_d = _train_est(CLUBCategorical(Dz, 4, 128), z, yc_dep)
    print(f"[CLUBCategorical] independent MI={mci_i:.4f}   dependent MI={mci_d:.4f}")
    assert mci_d > mci_i + 0.1, "Categorical CLUB failed to separate dependent from independent"
    print("all CLUB sanity checks passed ✓")
