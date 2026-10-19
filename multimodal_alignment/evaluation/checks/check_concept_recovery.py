"""Stage 2 — concept recovery: pooled-concat probes for {logg, age, binarity,
inclination}.

Each star's representation is the **concatenation across all modalities** of
its shared and residual tokens — the model's final feature vector. We do *not*
split per modality: ``AlignmentModule`` already zeroes the tokens of modalities
a star lacks (``module.py``: ``s = s * mask``), so the concatenation is
inherently zero-filled for missing modalities and needs no masking here.

Three feature spaces are probed per concept:

    shared   = concat_m shared_token_m      (Σ d_shared)
    residual = concat_m residual_token_m    (Σ d_res)
    full     = [shared ‖ residual]          (the model's final feature vector)

The disentanglement contrast is kept as

    Δ = score(shared) − score(residual)

Δ > 0 ⇒ the concept is concentrated in the shared stream; Δ < 0 ⇒ it lives in
the modality-private residual.

Two coverage levels
-------------------
The age / binarity / inclination labels are Kepler-derived, and most labelled
Kepler stars are single-survey — dropped from the min2 master, hence absent
from the aligned set. When the caller supplies an ``extra_*`` token set (the
Kepler-label record set, see ``kepler_label_master.py``), each concept is
probed at **two** coverage levels:

    aligned  — probe fit + tested on the multi-modal aligned set only.
               Answers "does the *alignment* encode the concept?"
    expanded — probe fit + tested on (aligned ∪ extra), the full labelled set.
               Answers "does the *representation* encode the concept?" — more
               statistical power, but ~70% single-stream so it leans toward
               measuring the frozen encoder rather than cross-modal alignment.

Each level fits its **own** probe (RidgeCV / logistic) with its own CV-selected
penalty — the probe is never fit on one population and transferred to another
(the pooled-concat sparsity pattern differs between them).

Probe protocol (spec §3.0): the alignment model is frozen; tokens are extracted
once; each (concept, space, level) cell trains its own probe on a deterministic
80/20 split — RidgeCV → R² for regression, logistic → ROC-AUC for
classification.

Each cell is *additionally* probed by a small set-transformer over the
per-modality token sequence (``transformer_probe.py``), recorded under ``*_xf``
keys. It is reported alongside — never replacing — the linear probe: the
shared/residual deltas are only comparable across the v6-v9 sweeps in their
linear form, since a high-capacity probe decodes concepts from almost any
representation and collapses the delta. The ``*_xf`` numbers answer the
separate question "is the concept *non-linearly* present?".

This check is **DIAGNOSTIC** — logg gating stays with ``check_logg_recovery``.
"""
from __future__ import annotations

import numpy as np

from multimodal_alignment.evaluation.types import CheckResult
from multimodal_alignment.evaluation.checks.check_logg_recovery import _r2_score


def _probe_regression(x_tr, y_tr, x_te, y_te) -> float:
    """R² of a cross-validated ridge probe on the held-out split.

    RidgeCV — not the closed-form OLS+tiny-ridge probe — because the pooled
    concat is high-dimensional (~1.5k-d) relative to the labelled-star count
    for sparse concepts (a few hundred inclination stars), where an
    under-regularized probe overfits to a wildly negative test R². The
    CV-selected penalty adapts to each feature space, so the shared / residual
    / full scores stay comparable despite their different dimensionalities.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x_tr)
    model = RidgeCV(alphas=np.logspace(-2, 6, 17))
    model.fit(scaler.transform(x_tr), y_tr)
    pred = model.predict(scaler.transform(x_te))
    return float(_r2_score(y_te, pred))


def _probe_classification(x_tr, y_tr, x_te, y_te) -> tuple[float, float]:
    """ROC-AUC + balanced accuracy of a logistic probe on the held-out split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score

    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        return float("nan"), float("nan")
    # StandardScaler sets scale=1 on zero-variance columns, so the all-zero
    # blocks contributed by modalities absent from every labelled star are
    # handled gracefully (they map to constant 0 and the probe ignores them).
    scaler = StandardScaler().fit(x_tr)
    clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    clf.fit(scaler.transform(x_tr), y_tr)
    prob = clf.predict_proba(scaler.transform(x_te))[:, 1]
    auc = float(roc_auc_score(y_te, prob))
    bacc = float(balanced_accuracy_score(y_te, (prob >= 0.5).astype(int)))
    return auc, bacc


def _build_spaces(shared_tokens: dict[str, np.ndarray],
                  residual_tokens: dict[str, np.ndarray],
                  mods: list[str]) -> dict[str, np.ndarray]:
    """Pooled cross-modality concat feature spaces, in a fixed modality order.
    Absent-modality tokens are already zero (AlignmentModule masks them), so
    the concatenation is the zero-filled cross-modality concatenation."""
    shared_concat = np.concatenate([shared_tokens[m] for m in mods], axis=1)
    residual_concat = np.concatenate([residual_tokens[m] for m in mods], axis=1)
    full_concat = np.concatenate([shared_concat, residual_concat], axis=1)
    return {"shared": shared_concat,
            "residual": residual_concat,
            "full": full_concat}


def _build_sequences(shared_tokens: dict[str, np.ndarray],
                     residual_tokens: dict[str, np.ndarray],
                     modality_mask: dict[str, np.ndarray],
                     mods: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-modality token *sequences* for the set-transformer probe.

    Unlike ``_build_spaces`` (which flattens to a pooled concat for the linear
    probe), this keeps the modality axis: ``{space: (X (N,M,d), valid (N,M))}``,
    modality order ``mods``. ``valid`` is the real-modality mask the probe feeds
    to attention as a padding mask — so absent modalities are ignored rather
    than zero-filled into the feature vector."""
    shared_seq = np.stack([shared_tokens[m] for m in mods], axis=1)
    residual_seq = np.stack([residual_tokens[m] for m in mods], axis=1)
    full_seq = np.concatenate([shared_seq, residual_seq], axis=2)
    valid = np.stack([np.asarray(modality_mask[m], dtype=bool) for m in mods],
                     axis=1)
    return {"shared": (shared_seq, valid),
            "residual": (residual_seq, valid),
            "full": (full_seq, valid)}


def _any_modality(modality_mask: dict[str, np.ndarray],
                  mods: list[str], n_rows: int) -> np.ndarray:
    """Boolean (n_rows,): star carries at least one modality."""
    any_m = np.zeros(n_rows, dtype=bool)
    for m in mods:
        any_m |= np.asarray(modality_mask[m], dtype=bool)
    return any_m


def _probe_one(spaces: dict[str, np.ndarray],
               seq: dict[str, tuple[np.ndarray, np.ndarray]] | None,
               vals: np.ndarray, kind: str,
               eligible: np.ndarray, rng: np.random.RandomState,
               test_fraction: float) -> dict:
    """Probe every feature space on one population (one coverage level).

    Returns ``{n, n_test, shared, residual, full, delta[, *_balanced_acc]}`` for
    the linear probe. When ``seq`` is given, a small set-transformer probe is
    also fit per space and recorded under ``*_xf`` keys (``delta_xf`` =
    shared_xf − residual_xf) — DIAGNOSTIC, reported alongside the linear probe,
    sharing the same deterministic 80/20 split.
    """
    idx = np.flatnonzero(eligible)
    n = len(idx)
    perm = rng.permutation(n)
    n_te = max(1, int(round(n * test_fraction)))
    te, tr = idx[perm[:n_te]], idx[perm[n_te:]]
    y_tr, y_te = vals[tr], vals[te]

    out: dict = {"n": int(n), "n_test": int(len(te))}
    for sname, X in spaces.items():
        if kind == "regression":
            out[sname] = _probe_regression(X[tr], y_tr, X[te], y_te)
        else:
            auc, bacc = _probe_classification(
                X[tr], y_tr.astype(int), X[te], y_te.astype(int))
            out[sname] = auc
            out[f"{sname}_balanced_acc"] = bacc
    out["delta"] = out["shared"] - out["residual"]

    # --- set-transformer probe — non-linear counterpart, reported alongside ---
    if seq is not None:
        try:
            from multimodal_alignment.evaluation.checks.transformer_probe \
                import fit_transformer_probe
            for sname, (X, valid) in seq.items():
                score, bacc = fit_transformer_probe(
                    X, valid, vals, tr, te, kind)
                out[f"{sname}_xf"] = score
                if kind != "regression":
                    out[f"{sname}_xf_balanced_acc"] = bacc
            out["delta_xf"] = out["shared_xf"] - out["residual_xf"]
        except Exception as exc:  # never let the probe break the gating eval
            out["xf_error"] = repr(exc)
    return out


def check_concept_recovery(
    shared_tokens: dict[str, np.ndarray],
    residual_tokens: dict[str, np.ndarray],
    modality_mask: dict[str, np.ndarray],
    concepts: dict[str, dict],
    *,
    extra_shared_tokens: dict[str, np.ndarray] | None = None,
    extra_residual_tokens: dict[str, np.ndarray] | None = None,
    extra_modality_mask: dict[str, np.ndarray] | None = None,
    extra_concepts: dict[str, np.ndarray] | None = None,
    default_min_stars: int = 2_000,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> CheckResult:
    """Run the pooled-concat concept-recovery probes.

    Parameters
    ----------
    shared_tokens, residual_tokens, modality_mask
        ``{modality: ndarray}`` for the aligned set — same row order across all.
    concepts
        ``{name: {"values": ndarray(N), "kind": "regression"|"classification",
        "min_stars": int (optional)}}``. Label arrays share the aligned token
        row order; missing values are NaN.
    extra_shared_tokens, extra_residual_tokens, extra_modality_mask
        Optional second token set — the Kepler-label record stars that are NOT
        in the aligned set (a disjoint extension; the caller dedups). When
        supplied, each concept is also probed on the **expanded** union.
    extra_concepts
        ``{name: ndarray}`` — concept label arrays for the extra stars, in the
        extra token row order. Required when the extra token set is given.
    """
    rng = np.random.RandomState(seed)
    full_coverage = extra_shared_tokens is not None

    # Fixed modality order → deterministic concatenation layout.
    mods = sorted(m for m in shared_tokens if m in residual_tokens)
    if not mods:
        return CheckResult(name="Concept recovery (pooled concat)",
                           status="DIAGNOSTIC")

    spaces = _build_spaces(shared_tokens, residual_tokens, mods)
    seq = _build_sequences(shared_tokens, residual_tokens, modality_mask, mods)
    any_aligned = _any_modality(modality_mask, mods, spaces["shared"].shape[0])

    union_spaces: dict[str, np.ndarray] | None = None
    union_seq: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    union_any: np.ndarray | None = None
    n_aligned = spaces["shared"].shape[0]
    if full_coverage:
        espaces = _build_spaces(extra_shared_tokens, extra_residual_tokens, mods)
        n_extra = espaces["shared"].shape[0]
        union_spaces = {k: np.concatenate([spaces[k], espaces[k]], axis=0)
                        for k in spaces}
        del espaces
        any_extra = _any_modality(extra_modality_mask, mods, n_extra)
        union_any = np.concatenate([any_aligned, any_extra])
        # per-modality token sequences for the union (transformer probe)
        u_shared = {m: np.concatenate(
            [shared_tokens[m], extra_shared_tokens[m]], axis=0) for m in mods}
        u_residual = {m: np.concatenate(
            [residual_tokens[m], extra_residual_tokens[m]], axis=0)
            for m in mods}
        u_mask = {m: np.concatenate(
            [np.asarray(modality_mask[m], dtype=bool),
             np.asarray(extra_modality_mask[m], dtype=bool)]) for m in mods}
        union_seq = _build_sequences(u_shared, u_residual, u_mask, mods)
        del u_shared, u_residual, u_mask

    matrix: dict[str, dict] = {}
    metric: dict[str, float] = {}

    for cname, spec in concepts.items():
        vals = np.asarray(spec["values"], dtype=float)
        kind = spec["kind"]
        min_stars = int(spec.get("min_stars", default_min_stars))

        # --- aligned coverage level -------------------------------------
        elig_a = any_aligned & np.isfinite(vals)
        aligned_part = None
        if int(elig_a.sum()) >= min_stars:
            aligned_part = _probe_one(spaces, seq, vals, kind, elig_a, rng,
                                      test_fraction)

        # --- expanded coverage level (full-coverage mode only) ----------
        expanded_part = None
        if full_coverage:
            evals = extra_concepts.get(cname) if extra_concepts else None
            if evals is None:
                evals = np.full(union_spaces["shared"].shape[0] - n_aligned,
                                np.nan)
            union_vals = np.concatenate([vals, np.asarray(evals, dtype=float)])
            elig_u = union_any & np.isfinite(union_vals)
            if int(elig_u.sum()) >= min_stars:
                expanded_part = _probe_one(union_spaces, union_seq, union_vals,
                                           kind, elig_u, rng, test_fraction)

        # --- assemble the per-concept cell ------------------------------
        if aligned_part is None and expanded_part is None:
            n_seen = int(elig_a.sum())
            matrix[cname] = {"kind": kind, "n": n_seen, "status": "SKIP",
                             "reason": f"{n_seen} labelled stars (< {min_stars})"}
            continue

        cell: dict = {"kind": kind, "status": "ok"}
        if not full_coverage:
            # Default mode — flat keys; linear keys stay byte-identical to the
            # pre-transformer-probe output, *_xf keys are additive.
            cell.update(aligned_part)
            metric[f"{cname}_full"] = aligned_part["full"]
            metric[f"{cname}_delta"] = aligned_part["delta"]
            metric[f"{cname}_n"] = aligned_part["n"]
            if "full_xf" in aligned_part:
                metric[f"{cname}_full_xf"] = aligned_part["full_xf"]
                metric[f"{cname}_delta_xf"] = aligned_part["delta_xf"]
        else:
            # Full-coverage — suffix the two levels so both land flat in the
            # report table / summary JSON.
            if aligned_part is not None:
                cell.update({f"{k}_aligned": v for k, v in aligned_part.items()})
                metric[f"{cname}_full"] = aligned_part["full"]
                metric[f"{cname}_delta"] = aligned_part["delta"]
                if "full_xf" in aligned_part:
                    metric[f"{cname}_full_xf"] = aligned_part["full_xf"]
                    metric[f"{cname}_delta_xf"] = aligned_part["delta_xf"]
            if expanded_part is not None:
                cell.update({f"{k}_expanded": v for k, v in expanded_part.items()})
                metric[f"{cname}_full_exp"] = expanded_part["full"]
                metric[f"{cname}_n_exp"] = expanded_part["n"]
                if "full_xf" in expanded_part:
                    metric[f"{cname}_full_exp_xf"] = expanded_part["full_xf"]
                    metric[f"{cname}_delta_exp_xf"] = expanded_part["delta_xf"]
        matrix[cname] = cell

    feature_dims = {k: int(v.shape[1]) for k, v in spaces.items()}
    name = ("Concept recovery (pooled concat — logg/age/binarity/inclination, "
            "shared/residual/full")
    name += ", aligned+expanded coverage)" if full_coverage else ")"

    return CheckResult(
        name=name,
        status="DIAGNOSTIC",
        metric=metric,
        threshold={"test_fraction": test_fraction,
                   "default_min_stars": default_min_stars},
        # Keyed by concept (not modality), but per_modality is the field the
        # report renders as a table and the summary JSON persists — so the full
        # per-concept matrix lands on disk instead of being lost to memory.
        per_modality=matrix,
        diagnostics={"modality_order": mods,
                     "feature_dims": feature_dims,
                     "full_coverage": full_coverage,
                     "n_aligned": int(n_aligned)},
    )
