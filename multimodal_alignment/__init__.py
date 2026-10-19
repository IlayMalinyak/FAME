"""
Full-multimodal alignment pipeline.

A self-contained MultiDESA pipeline that aligns frozen encoder features from
six astronomical modalities (kepler, lamost, apogee, tess, gaia, galah) into a
shared latent space, then probes the shared/residual disentanglement against
logg, age, binarity and inclination.

Ported from the MultiLLM Kepler-anchored alignment code (which stays untouched
as the Kepler-only baseline). This pipeline is Gaia-anchored, 6-modality, and
reuses MultiLLM only for the cached encoder features (`encoder_cache`).

See `full_multimodal_alignment.md` for the design spec.
"""
