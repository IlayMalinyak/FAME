"""Graph-Laplacian smoothness ("weak manifold regularization") over a FIXED
physical-label space, for the TESS causal / vanilla SimCLR arms.

Ported from FAME (`multimodal_alignment/alignment/options/option_c.py`:
`_laplacian_smoothness` + `_eps_kernel_smoothness`) with three deliberate
changes, each forced by a property of THIS setting. They are listed here
because none of them is cosmetic:

1. **Masked reference metric (missing labels).** FAME required every reference
   coordinate to be finite and dropped the rest. Here the reference space is
   (Teff, logg, log10 Prot) and the three are missing in different stars:
   on the lf=1.0 TESS-sector population 99.3% have Prot but only 35% also have
   Teff/logg. Requiring all three would drop two thirds of every batch. So the
   pairwise distance is the MEAN OVER THE COORDINATES THE PAIR SHARES,

       d2_ab = (1/|S_ab|) * sum_{k in S_ab} (c_ak - c_bk)^2,
       S_ab  = {k : c_ak and c_bk both finite}

   and a pair with no shared coordinate carries no edge. A star with NO finite
   coordinate is not a node at all, so the term is exactly inert (a zero with no
   grad_fn contribution) when a batch has no labels — which is the whole point
   of calling this "weak" regularization rather than supervision.

   Because the coordinates are z-scored first, the per-shared-dim MEAN (not sum)
   is what makes a 1-coordinate distance commensurate with a 3-coordinate one.

2. **kNN graph, NOT the fixed-eps graph.** The alpha=1 study used a truncated
   fixed-bandwidth kernel, and its own conclusion was that in-batch connectivity
   at batch 256 already needed "3.4x batch, or variable bandwidth"
   (docs/alpha1_smoothness_prior.md). This arm runs at batch 32 PER RANK, i.e.
   ~13x smaller, where a fixed-eps graph is empty at any eps that is not itself
   over-smoothing. The kNN construction gives every valid node exactly k edges by
   definition, so connectivity is guaranteed and `sigma` stays a LOCAL scale
   (the median over kNN edge distances). A dense graph with a global median
   bandwidth would NOT be a manifold regularizer -- it would pull every pair
   together roughly equally, i.e. a global contraction.

3. **The embedding is batch-standardized before the Dirichlet energy.** FAME
   applied the term under VICReg, whose variance hinge pins per-dimension
   std ~ 1, so `|z_a - z_b|^2` could not be gamed. NT-Xent operates on the
   PROJECTOR output through a cosine, which leaves the backbone embedding's
   scale completely free -- an unstandardized smoothness term would then be
   minimized to machine zero by shrinking ||z||, i.e. collapse. Standardizing
   per dimension makes the term exactly invariant to any global rescaling of z,
   so the only way to lower it is to actually re-order neighbours. The std is
   NOT detached: differentiating through it is what makes the invariance exact.

alpha = 1 is the Coifman-Lafon anisotropic (density-normalized) diffusion
exponent: dividing the kernel by the local densities q_a q_b removes the
sampling-density bias so the graph Laplacian converges to the Laplace-Beltrami
operator rather than the density-weighted Fokker-Planck operator. Here q is
estimated IN-BATCH as q_a = sum_b K_ab over a's kNN edges. That is the textbook
estimator and, unlike the eps-graph case that forced FAME to precompute a global
q table, it is always well-defined: every valid node has at least one edge.

    K_ab   = exp(-d2_ab / (2 sigma^2)) on the symmetrized kNN edge set, K_aa = 0
    alpha=1: K_ab <- K_ab / (q_a q_b),   q_a = sum_b K_ab
    L      = sum_ab K_ab |zhat_a - zhat_b|^2 / (d_z * sum_ab K_ab)

The global sum(K) denominator is a scale-setter only (it keeps lambda_smooth = 1
commensurate with FAME's estimator); it does not change the density exponent.
"""
import torch
import torch.distributed as dist


class _GatherLayer(torch.autograd.Function):
    """all_gather that propagates gradients back to the local slice.

    ``torch.distributed.all_gather`` is not differentiable; this is the standard
    contrastive-DDP wrapper around it. Backward hands each rank the slice of the
    incoming gradient that belongs to its own rows.
    """

    @staticmethod
    def forward(ctx, x):
        ctx.rank = dist.get_rank()
        out = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(out, x.contiguous())
        return tuple(out)

    @staticmethod
    def backward(ctx, *grads):
        return grads[ctx.rank]


def _ddp_ok(local_n):
    """True when every rank brought the SAME number of rows, so ``all_gather``
    is safe. Ragged shapes make all_gather hang rather than fail, and a hang on
    a 6 h job is expensive, so this costs one 1-element all_gather per step to
    rule out. Every rank sees the same sizes and therefore makes the same
    decision -- which is what keeps the collective calls symmetric.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return False, 1
    ws = dist.get_world_size()
    if ws < 2:
        return False, ws
    dev = torch.device('cuda', torch.cuda.current_device()) if torch.cuda.is_available() else None
    t = torch.tensor([local_n], device=dev)
    sizes = [torch.zeros_like(t) for _ in range(ws)]
    dist.all_gather(sizes, t)
    return all(int(x.item()) == local_n for x in sizes), ws


def _masked_pairwise_sq(c, m):
    """Mean-per-SHARED-coordinate squared distance and the shared-count matrix.

    c : [n, d] reference coordinates, NaN where the label is missing
    m : [n, d] bool, finite mask of ``c``
    returns (d2 [n, n], n_shared [n, n])
    """
    cf = torch.nan_to_num(c, nan=0.0)
    diff2 = (cf[:, None, :] - cf[None, :, :]).pow(2)            # [n, n, d]
    shared = (m[:, None, :] & m[None, :, :]).to(diff2.dtype)    # [n, n, d]
    n_shared = shared.sum(-1)                                   # [n, n]
    d2 = (diff2 * shared).sum(-1) / n_shared.clamp_min(1.0)
    return d2, n_shared


def laplacian_smoothness(z, ref, eps=0.2, k=8, alpha=1.0, normalize='none',
                         bandwidth='fixed', truncate=None, require_all=False,
                         gather=False):
    """Density-normalized graph-Laplacian smoothness of ``z`` over label space ``ref``.

    Computed ENTIRELY IN LOG SPACE. This is not a micro-optimization -- it is what
    makes alpha=1 work at all. In exact arithmetic alpha=1 is per-node
    scale-covariant: if every edge of a sits in a sparse region and carries a
    common factor c, then q_a = c*s_a and K_ab/(q_a q_b) = k_ab/(s_a s_b) -- the c
    CANCELS, which is exactly the density correction alpha=1 exists to apply. But
    a global bandwidth set by a dense region drives the sparse edges' exponent to
    -1e4 or worse, `exp()` returns EXACTLY 0 (float32 underflows past -88,
    float64 past -745), q_a is then EXACTLY 0, and the ratio is 0/0: the
    information alpha=1 needs has already been destroyed. Working with log K,
    logsumexp for log q, and a final log-domain normalization by sum(W) never
    materializes the underflowing quantity, so the cancellation happens as the
    mathematics says it should.

        log K_ab = -d2_ab / (2 sigma_ab^2)        [-inf where the pair has no edge]
        log q_a  = logsumexp_b log K_ab
        log W_ab = log K_ab - alpha*(log q_a + log q_b)
        L        = sum_ab exp(log W_ab - logsumexp(log W)) * |zhat_a - zhat_b|^2 / d_z

    Parameters
    ----------
    z    : [B, d_z]  embedding to regularize (the PROBED, clean one).
    ref  : [B, d_c]  fixed reference coordinates, already z-scored, NaN = missing.
           Constant catalog data, never a model output, so the graph it induces
           cannot be collapsed away by the embedding -- the structural analogue of
           a stop-gradient on the target.
    eps  : fixed kernel bandwidth (``bandwidth='fixed'``), in reference-space units.
    k    : neighbours per node for the kNN bandwidth rules.
    alpha: Coifman-Lafon density exponent. 1.0 = density-normalized
           (Laplace-Beltrami); 0.0 = the plain estimator.
    normalize: 'none' (default -- FAME's term verbatim; requires something else in
           the objective to pin the scale of z, e.g. a VICReg variance hinge) or
           'batchstd' (per-dimension batch standardization, making the term exactly
           invariant to rescaling z; use when the objective does NOT pin the scale).
    bandwidth: 'fixed'    = one global eps, FAME's alpha=1 estimator
               'median'   = one global sigma = median over kNN edges (FAME alpha=0)
               'selftune' = per-node sigma from the k-th NN distance
    truncate: hard-zero pairs beyond ``truncate * eps`` (FAME used 3.0 as a
           sparsity optimization at batch 512). None = no truncation, which is
           both cheaper at batch 32 and strictly closer to the continuum kernel:
           truncation is an exact mask, so unlike underflow no arithmetic can
           recover a node it isolates.
    require_all: only stars with EVERY reference coordinate become nodes. False
           = the masked metric, where a pair's distance is the mean over the
           coordinates it shares.
    gather: build the graph on the embeddings of ALL DDP ranks, not just this
           one. This is what makes ``require_all=True`` usable: on this data only
           34.6% of stars carry all three coordinates, so a per-rank batch of 32
           yields ~11 nodes (n_eff 2.1), while 8 gathered ranks yield ~88
           (n_eff 6.2 at eps=0.15). Only the GRAPH is gathered -- the VICReg
           statistics stay per-rank, so the objective itself is unchanged.

           The returned loss is multiplied by ``world_size`` when gathering.
           Every rank computes the SAME scalar over the SAME global node set, and
           DDP then AVERAGES the parameter gradients; since each rank's backward
           only carries its own slice, that average is 1/world_size of the true
           gradient. ``diag['smooth_raw']`` holds the unscaled, interpretable
           value -- log that one, not the return.

    Returns
    -------
    (loss, diag). When the batch carries no usable graph the loss is a plain zero
    with no graph attached, so adding it with any weight contributes exactly
    nothing to the backward.
    """
    dev = z.device
    zero = torch.zeros((), device=dev)
    diag = {'smooth_n_valid': zero.clone(), 'smooth_mean_nbr': zero.clone(),
            'smooth_w1coord': zero.clone(), 'smooth_w3coord': zero.clone(),
            'smooth_raw': zero.clone()}
    if ref is None:
        return zero, diag

    # ── cross-rank gather ──────────────────────────────────────────────────
    # UNCONDITIONAL: it happens before any early return, because a rank that
    # skipped the collective while the others entered it would deadlock the job.
    scale = 1.0
    if gather:
        ok, ws = _ddp_ok(int(z.shape[0]))
        if ok:
            z = torch.cat(_GatherLayer.apply(z), dim=0)
            with torch.no_grad():
                r_out = [torch.zeros_like(ref) for _ in range(ws)]
                dist.all_gather(r_out, ref.contiguous())
            ref = torch.cat(r_out, dim=0)
            scale = float(ws)

    with torch.autocast('cuda', enabled=False):
        mask = torch.isfinite(ref)
        valid = mask.all(dim=1) if require_all else mask.any(dim=1)
        n_valid = int(valid.sum())
        diag['smooth_n_valid'] = torch.tensor(float(n_valid), device=dev)
        if n_valid < 2:
            return zero, diag                          # inert: no usable labels

        c = ref[valid].float()
        m = mask[valid]
        zv = z[valid].float()
        n_ref = ref.shape[1]

        with torch.no_grad():
            d2, n_shared = _masked_pairwise_sq(c, m)
            n = d2.shape[0]
            eye = torch.eye(n, dtype=torch.bool, device=dev)
            defined = (n_shared > 0) & ~eye            # no shared coordinate => no edge
            if not bool(defined.any()):
                return zero, diag

            if bandwidth == 'fixed':
                denom = 2.0 * float(eps) ** 2
                edges = defined
                if truncate is not None:
                    edges = edges & (d2 < (float(truncate) * float(eps)) ** 2)
                    if not bool(edges.any()):
                        return zero, diag
            else:
                d2_sel = torch.where(defined, d2,
                                     torch.full_like(d2, float('inf')))
                kk = int(min(max(int(k), 1), n - 1))
                idx = d2_sel.topk(kk, dim=1, largest=False).indices
                knn = torch.zeros_like(defined)
                knn.scatter_(1, idx, True)
                knn &= defined
                knn = knn | knn.T
                if not bool(knn.any()):
                    return zero, diag
                edges = knn
                if bandwidth == 'median':
                    denom = 2.0 * d2[knn].median().clamp_min(1e-12)
                elif bandwidth == 'selftune':
                    kd = d2_sel.gather(1, idx)
                    kd = torch.where(torch.isfinite(kd), kd, torch.zeros_like(kd))
                    s_a2 = kd.max(dim=1).values
                    fl = (s_a2[s_a2 > 0].median() * 1e-6
                          if bool((s_a2 > 0).any())
                          else torch.tensor(1e-12, device=dev))
                    s_a = s_a2.clamp_min(fl.clamp_min(1e-12)).sqrt()
                    denom = 2.0 * s_a[:, None] * s_a[None, :]
                else:
                    raise ValueError(f"bandwidth must be 'fixed'|'median'|"
                                     f"'selftune', got {bandwidth!r}")

            neg_inf = torch.tensor(float('-inf'), device=dev)
            log_k = torch.where(edges, -d2 / denom, neg_inf.expand_as(d2))
            log_q = torch.logsumexp(log_k, dim=1)
            isolated = ~torch.isfinite(log_q)          # no edge at all
            log_q = torch.where(isolated, torch.zeros_like(log_q), log_q)
            log_w = log_k - alpha * (log_q[:, None] + log_q[None, :])
            log_w = torch.where(isolated[:, None] | isolated[None, :],
                                neg_inf.expand_as(log_w), log_w)
            if not bool(torch.isfinite(log_w).any()):
                return zero, diag
            W = torch.exp(log_w - torch.logsumexp(log_w.flatten(), 0))

            diag['smooth_mean_nbr'] = _effective_neighbours(W)
            # Which pair types actually carry the weight. On this reference space
            # most pairs share only log_prot, so without this the graph's real
            # content is invisible.
            diag['smooth_w1coord'] = W[(n_shared == 1) & edges].sum()
            diag['smooth_w3coord'] = W[(n_shared == n_ref) & edges].sum()

        if normalize == 'batchstd':
            # Exactly invariant to rescaling z: the ONLY defence when the objective
            # itself does not pin the scale (NT-Xent acts on the projector through a
            # cosine and leaves ||z|| free, so an unnormalized term is minimized by
            # shrinking z). The std floor is RELATIVE, not an absolute epsilon: an
            # absolute `+1e-5` is 1% of a std of 1e-3 and reopens the loophole.
            sd = zv.std(dim=0)
            zh = (zv - zv.mean(dim=0)) / sd.clamp_min(
                1e-6 * sd.mean().clamp_min(1e-30))
        elif normalize == 'none':
            zh = zv
        else:
            raise ValueError(f"normalize must be 'batchstd'|'none', got {normalize!r}")

        z2 = (zh[:, None, :] - zh[None, :, :]).pow(2).mean(dim=-1)
        loss = (W * z2).sum()

    diag['smooth_raw'] = loss.detach()
    return loss * scale, diag


def _effective_neighbours(W):
    """exp(entropy) of each node's normalized edge weights, averaged. A hard kNN
    graph with k edges of equal weight gives k; a kernel graph gives the
    perplexity of its neighbourhood. Comparable across bandwidth rules, which a
    raw edge count is not."""
    rw = W / W.sum(dim=1, keepdim=True).clamp_min(1e-30)
    ent = -(rw * torch.log(rw.clamp_min(1e-30))).sum(dim=1)
    return torch.exp(ent).mean()


class SmoothnessTerm:
    """Config-driven wrapper. ``enabled=False`` (or a missing ``Smooth`` block)
    makes every call a no-op returning a plain zero, so a config without the
    block reproduces the baseline arms bit-for-bit."""

    def __init__(self, cfg):
        cfg = cfg or {}
        self.enabled = bool(cfg.get('enabled', False))
        self.weight = float(cfg.get('lambda_smooth', 1.0))
        self.eps = float(cfg.get('eps', 0.2))
        self.k = int(cfg.get('k', 8))
        self.alpha = float(cfg.get('alpha', 1.0))
        self.normalize = str(cfg.get('normalize', 'none'))
        self.bandwidth = str(cfg.get('bandwidth', 'fixed'))
        tr = cfg.get('truncate', None)
        self.truncate = float(tr) if tr else None
        self.require_all = bool(cfg.get('require_all_coords', False))
        self.gather = bool(cfg.get('gather', False))
        self.ref_labels = list(cfg.get('ref_labels', ['teff', 'logg', 'log_prot']))

    def __bool__(self):
        return self.enabled and self.weight > 0.0

    def __call__(self, z, ref):
        if not self or ref is None:
            zero = torch.zeros((), device=z.device)
            return zero, {'smooth_n_valid': zero.clone(),
                          'smooth_mean_nbr': zero.clone(),
                          'smooth_w1coord': zero.clone(),
                          'smooth_w3coord': zero.clone(),
                          'smooth_raw': zero.clone()}
        return laplacian_smoothness(
            z, ref, eps=self.eps, k=self.k, alpha=self.alpha,
            normalize=self.normalize, bandwidth=self.bandwidth,
            truncate=self.truncate, require_all=self.require_all,
            gather=self.gather)

    def __repr__(self):
        if not self.enabled:
            return "SmoothnessTerm(disabled)"
        bw = (f"fixed eps={self.eps}" if self.bandwidth == 'fixed'
              else f"{self.bandwidth} k={self.k}")
        return (f"SmoothnessTerm(lambda={self.weight}, alpha={self.alpha}, "
                f"{bw}, trunc={self.truncate}, norm={self.normalize}, "
                f"require_all={self.require_all}, gather={self.gather}, "
                f"ref={self.ref_labels})")


def uniform_measure_weights(ref, eps=0.2, clamp_max=20.0):
    """Per-star 1/q weights for density-normalized (uniform-measure) VICReg
    statistics — FAME's ``vicreg_measure: 'uniform'``.

    ``q`` is the SAME in-batch kernel density the alpha=1 graph normalizes by, so
    one density estimate serves both and no precomputed density artifact is
    needed. (FAME precomputed a global q table because its truncated eps-graph
    left nodes with q = 0; without the truncation every node has a finite q.)

    Returns ``(w, mask)`` with ``w`` summing to 1 over the valid stars, or
    ``(None, None)`` when fewer than two stars carry a reference coordinate — in
    which case the caller must fall back to unweighted statistics.
    """
    if ref is None:
        return None, None
    with torch.autocast('cuda', enabled=False):
        mask = torch.isfinite(ref)
        valid = mask.any(dim=1)
        if int(valid.sum()) < 2:
            return None, None
        c = ref[valid].float()
        m = mask[valid]
        with torch.no_grad():
            d2, n_shared = _masked_pairwise_sq(c, m)
            n = d2.shape[0]
            eye = torch.eye(n, dtype=torch.bool, device=ref.device)
            defined = (n_shared > 0) & ~eye
            neg_inf = torch.tensor(float('-inf'), device=ref.device)
            log_k = torch.where(defined, -d2 / (2.0 * float(eps) ** 2),
                                neg_inf.expand_as(d2))
            log_q = torch.logsumexp(log_k, dim=1)
            # isolated stars get the neutral weight (q = 1 => w = 1), matching
            # FAME's SmoothDensityTable fallback for label-less stars.
            log_q = torch.where(torch.isfinite(log_q), log_q,
                                torch.zeros_like(log_q))
            w = torch.exp(-log_q).clamp(max=float(clamp_max))
            w = w / w.sum().clamp_min(1e-12)
    return w, valid
