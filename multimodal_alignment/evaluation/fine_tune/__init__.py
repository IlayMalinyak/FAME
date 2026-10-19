"""Fine-tuning probes for downstream-concept eval.

Evaluates the alignment module's frozen features (shared / residual / full)
on age / binarity / inclination with multiple probe families — Ridge,
Logistic, MLP. Complements the existing linear-only ``check_concept_recovery``
by adding non-linear capacity (MLP) and structured per-channel binarity
probes against the wide ``binaries_dataset.parquet``.

Convention: "fine-tune" here means probe-head training on FROZEN alignment
features, not gradient flow through the alignment encoder. The encoder stays
fixed; only the probe parameters update.
"""
