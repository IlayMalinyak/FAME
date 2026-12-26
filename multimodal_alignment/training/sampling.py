"""
Modality-pair-balanced sampling for full-multimodal alignment training.

Modality-pair overlaps span ~40x (tess×lamost ~822k vs kepler×apogee ~21k).
Uniform star sampling starves the rare pairs; `ModalityPairBalancedSampler`
weights each star by its RAREST constituent modality pair so every pair gets
comparable gradient signal per epoch.

`subsample_indices` provides the fixed seeded ~200k subsample for the sweep.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import torch
from torch.utils.data import Sampler

from multimodal_alignment.dataset import MODALITY_NAMES


def star_modalities(dataset, star_ids) -> list[list[str]]:
    """Per star, the list of modality names with a cached feature."""
    caches = dataset._caches
    return [[m for m in MODALITY_NAMES if m in caches and caches[m].has(sid)]
            for sid in star_ids]


def modality_pair_weights(dataset, star_ids):
    """Per-star sampling weight + the pair-frequency table.

    weight(star) = 1 / (size of the rarest modality pair the star carries).
    Pair frequencies are counted over `star_ids` itself, so balancing is
    relative to the split being sampled. Returns (weights, pair_count).
    """
    mods = star_modalities(dataset, star_ids)
    pair_count: dict[frozenset, int] = {}
    star_pairs: list[list[frozenset]] = []
    for ms in mods:
        pairs = [frozenset(p) for p in combinations(sorted(ms), 2)]
        star_pairs.append(pairs)
        for p in pairs:
            pair_count[p] = pair_count.get(p, 0) + 1

    weights = np.zeros(len(star_ids), dtype=np.float64)
    for i, pairs in enumerate(star_pairs):
        if pairs:
            weights[i] = max(1.0 / pair_count[p] for p in pairs)
    total = weights.sum()
    if total > 0:
        weights /= total
    return weights, pair_count


class ModalityPairBalancedSampler(Sampler):
    """Weighted sampler equalizing modality-pair representation per epoch.

    Yields **dataset indices** — use as ``DataLoader(dataset, sampler=...)``.
    Call ``set_epoch`` each epoch so the draw varies (and stays reproducible).

    Parameters
    ----------
    dataset : MultimodalRecordDataset
    indices : sequence[int]
        Dataset indices of the split to sample (e.g. the train split).
    num_samples : int | None
        Samples drawn per epoch; defaults to len(indices).
    seed : int
        Base RNG seed; the per-epoch seed is seed + epoch.
    """

    def __init__(self, dataset, indices, num_samples: int | None = None,
                 seed: int = 0):
        self.indices = np.asarray(indices, dtype=np.int64)
        star_ids = [dataset.ids[i] for i in self.indices]
        weights, self.pair_count = modality_pair_weights(dataset, star_ids)
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_samples = int(num_samples) if num_samples else len(self.indices)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        picks = torch.multinomial(self.weights, self.num_samples,
                                  replacement=True, generator=g)
        return iter(self.indices[picks.numpy()].tolist())

    def __len__(self) -> int:
        return self.num_samples


def subsample_indices(n_total: int, size: int | None, seed: int) -> np.ndarray:
    """Deterministic random subsample of range(n_total) — the sweep's fixed
    ~200k subsample. size None/>=n_total returns the full range. Sorted."""
    if size is None or size >= n_total:
        return np.arange(n_total, dtype=np.int64)
    rng = np.random.RandomState(seed)
    return np.sort(rng.choice(n_total, size=int(size), replace=False)).astype(np.int64)


# ---------------------------------------------------------------------------
# n>=1 (multimodal + unimodal) stratified subset for the residual-SSL study
# ---------------------------------------------------------------------------

def _id_modality_membership(dataset) -> dict[int, list[str]]:
    """{anchor_id -> [modalities present]} over the dataset's cache set.

    Mirrors `MultimodalRecordDataset._build_id_list` membership counting:
    a cache contributes an anchor only if it is in the crossmatch+fallback
    union, so foreign cache IDs cannot leak in.
    """
    all_ids = set(dataset._catalog_df.index)
    for cache in dataset._caches.values():
        if cache._fallback_anchor_to_idx:
            all_ids |= set(cache._fallback_anchor_to_idx.keys())
    membership: dict[int, list[str]] = {}
    for mod_name, cache in dataset._caches.items():
        for aid in (cache.anchor_ids & all_ids):
            membership.setdefault(aid, []).append(mod_name)
    return membership


def build_stratified_min1_subset(
    dataset, size: int, uni_frac: float = 0.5, seed: int = 42,
    exclude: set[int] | None = None,
) -> list[int]:
    """Build a fixed `size`-star subset of an ``aligned_min1`` dataset that
    contains BOTH multimodal (n>=2) and unimodal (n==1) stars of every kind.

    `uni_frac` of the budget goes to unimodal stars, split evenly across the
    available single modalities (capped per modality by availability); the rest
    goes to a random draw of multimodal stars. Returns DATASET INDICES (into
    `dataset.ids`), shuffled. Deterministic in `seed`.

    `exclude` — DATASET INDICES removed from the candidate pools BEFORE the
    draw, so the returned subset still has exactly `size` stars. That ordering
    is the point: the held-out-edge experiment must change the STRUCTURE of the
    training set without changing its SIZE, or the ablated arm is confounded
    with a smaller training run. Filtering after the draw would shrink it.
    Default None keeps the draw bit-identical to every published run.
    """
    membership = _id_modality_membership(dataset)
    id_to_idx = {sid: i for i, sid in enumerate(dataset.ids)}
    exclude = exclude or set()

    multi: list[int] = []
    uni: dict[str, list[int]] = {m: [] for m in dataset._caches}
    for aid, mods in membership.items():
        if aid not in id_to_idx or id_to_idx[aid] in exclude:
            continue
        if len(mods) >= 2:
            multi.append(aid)
        elif len(mods) == 1:
            uni[mods[0]].append(aid)

    rng = np.random.RandomState(seed)
    n_uni_budget = int(round(size * uni_frac))
    n_multi_budget = size - n_uni_budget

    chosen: list[int] = []
    # Unimodal: even per-modality split, capped by availability. Any shortfall
    # in one modality spills over to the multimodal budget (counted below).
    mod_names = [m for m in uni if uni[m]]
    per_mod = n_uni_budget // max(len(mod_names), 1)
    for m in mod_names:
        pool = uni[m]
        k = min(per_mod, len(pool))
        if k > 0:
            chosen.extend(rng.choice(pool, size=k, replace=False).tolist())

    # Multimodal: fill the remaining budget (its own share + any uni shortfall).
    n_multi = min(size - len(chosen), len(multi))
    if n_multi > 0:
        chosen.extend(rng.choice(multi, size=n_multi, replace=False).tolist())

    # Top-up from whatever unimodal pools still have capacity. Reached only when
    # the multimodal pool cannot absorb the shortfall -- i.e. when there are few
    # or no multimodal stars at all. That is exactly the held-out-edge pair-only
    # arm: with Kepler x LAMOST removed, a {kepler_lc, lamost} run has NO
    # multimodal stars left (every pair was an E_KL star), and without this the
    # arm would train on 99,053 stars against the other arms' 300,000 -- a size
    # confound on top of the structural one the experiment is testing.
    # No-op for the six-modality recipe, where every unimodal pool is exhausted
    # by the even split and the multimodal pool covers the rest.
    taken = set(chosen)
    while len(chosen) < size:
        room = {m: [a for a in uni[m] if a not in taken] for m in mod_names}
        room = {m: v for m, v in room.items() if v}
        if not room:
            break
        k = max((size - len(chosen)) // len(room), 1)
        for m, pool in room.items():
            if len(chosen) >= size:
                break
            take = min(k, len(pool), size - len(chosen))
            add = rng.choice(pool, size=take, replace=False).tolist()
            chosen.extend(add)
            taken.update(add)

    idxs = [id_to_idx[a] for a in chosen]
    rng.shuffle(idxs)
    return idxs


class MixedModalitySampler(Sampler):
    """Weighted sampler over a mixed uni/multi-modal index set.

    Multimodal stars are drawn with the rarest-pair weighting of
    `ModalityPairBalancedSampler` (so rare cross-survey pairs keep gradient);
    unimodal stars are drawn balanced across the single modalities. Each epoch
    draws a fixed `uni_frac` of `num_samples` from the unimodal pool and the
    rest from the multimodal pool, then shuffles so batches mix both.

    Exposes `pair_count` (multimodal only) so the VICReg pair-weighting hook
    (`loss_module.set_pair_weights`) works unchanged.
    """

    def __init__(self, dataset, indices, uni_frac: float = 0.5,
                 num_samples: int | None = None, seed: int = 0):
        self.indices = np.asarray(indices, dtype=np.int64)
        star_ids = [dataset.ids[i] for i in self.indices]
        mods = star_modalities(dataset, star_ids)
        is_multi = np.array([len(m) >= 2 for m in mods], dtype=bool)
        self.multi_pos = np.where(is_multi)[0]
        self.uni_pos = np.where(~is_multi)[0]

        if self.multi_pos.size:
            w_multi, self.pair_count = modality_pair_weights(
                dataset, [star_ids[p] for p in self.multi_pos])
        else:
            w_multi, self.pair_count = np.zeros(0), {}

        if self.uni_pos.size:
            uni_mod = [mods[p][0] for p in self.uni_pos]
            counts: dict[str, int] = {}
            for m in uni_mod:
                counts[m] = counts.get(m, 0) + 1
            w_uni = np.array([1.0 / counts[m] for m in uni_mod], dtype=np.float64)
            w_uni /= w_uni.sum()
        else:
            w_uni = np.zeros(0)

        self.w_multi = torch.as_tensor(w_multi, dtype=torch.double)
        self.w_uni = torch.as_tensor(w_uni, dtype=torch.double)
        # "pool": the unimodal stars' own share of the train set (leak-free runs, where the pool is ~0.4%, not ~15%)
        self.uni_frac = (self.uni_pos.size / max(len(self.indices), 1) if uni_frac == "pool" else float(uni_frac))
        self.num_samples = int(num_samples) if num_samples else len(self.indices)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        has_uni = self.uni_pos.size > 0
        has_multi = self.multi_pos.size > 0
        n_uni = int(round(self.num_samples * self.uni_frac)) if has_uni else 0
        n_multi = self.num_samples - n_uni
        if not has_multi:
            n_uni, n_multi = self.num_samples, 0
        if not has_uni:
            n_uni, n_multi = 0, self.num_samples

        picks: list[np.ndarray] = []
        if n_multi > 0:
            pm = torch.multinomial(self.w_multi, n_multi, replacement=True,
                                   generator=g).numpy()
            picks.append(self.indices[self.multi_pos[pm]])
        if n_uni > 0:
            pu = torch.multinomial(self.w_uni, n_uni, replacement=True,
                                  generator=g).numpy()
            picks.append(self.indices[self.uni_pos[pu]])
        out = np.concatenate(picks) if picks else self.indices[:0]
        perm = torch.randperm(len(out), generator=g).numpy()
        return iter(out[perm].tolist())

    def __len__(self) -> int:
        return self.num_samples
