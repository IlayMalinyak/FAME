"""Sector-homogeneous batches for the instrument NT-Xent ("same-sector hard
negatives").

Why. The instrument branch of the nostem/latent causal models is trained with
NT-Xent(z_inst(anchor), z_inst(negative)) where the positive pair is (anchor,
negative) = two DIFFERENT stars of the SAME sector and the in-batch negatives
are everything else in the batch. With ordinary shuffled batches those in-batch
negatives are almost all OTHER sectors, so sector identity alone separates the
positive pair from the negatives and the contrastive task is solved without
looking at anything the pair shares beyond the sector. The contaminant-injection
arms (docs/contaminant_injection_results.md) showed exactly this: z_inst never
encoded the contaminant that anchor and negative share (cos(clean, blend) = 1.00
at D > 1). Here every batch is drawn from ONE sector, so sector identity is
constant within the batch and carries no contrastive signal; the only content
that distinguishes the positive pair from the in-batch negatives is what the
pair shares beyond the sector (with injection: the contaminant light curve at
its dilution D).

What. A DistributedSampler drop-in (so nn/train.py::get_sampler_from_dataloader
finds it and calls set_epoch) that yields (star_idx, sector) tuples; the dataset
uses the tuple to FORCE that star's anchor sector (dataset/tess_triplet.py
__getitem__). Per epoch, each star contributes ONE view: a sector drawn
uniformly from its sectors (seeded by epoch, like DistributedSampler's shuffle),
so an epoch has the same number of anchors as the baseline. Views are grouped by
sector, cut into blocks of `block_size` (== Data.batch_size for pure batches),
the blocks are shuffled and dealt round-robin to the ranks. Stars left over in a
sector after cutting (< block_size) are dropped for that epoch (a different
subset each epoch). With block_size == batch_size and DataLoader(drop_last=True)
every batch on every rank is one sector.

Assumptions (mine, not from a paper):
  * one anchor per star per epoch keeps the epoch length comparable to the
    baseline (within the per-sector remainder loss, < block_size per sector);
  * `block_size` < batch_size gives batches of batch_size/block_size sectors —
    a softer version, kept as a knob, not used by the arms.
"""
from __future__ import annotations

import math
from typing import Iterator, List, Tuple

import numpy as np
import torch
from torch.utils.data.distributed import DistributedSampler


class SectorBlockSampler(DistributedSampler):
    def __init__(self, dataset, block_size: int, num_replicas: int = 1,
                 rank: int = 0, seed: int = 0, drop_tail: bool = True):
        # DistributedSampler.__init__ wants a process group when num_replicas is
        # None; we always pass explicit values (world_size==1 -> 1 / 0).
        super().__init__(dataset, num_replicas=num_replicas, rank=rank,
                         shuffle=True, seed=seed, drop_last=True)
        assert block_size >= 2, 'a block needs >= 2 stars for in-batch negatives'
        self.block_size = int(block_size)
        self.drop_tail = drop_tail
        # (star_idx -> list of sectors) from the dataset's parsed paths
        self.star_sectors: List[List[int]] = []
        for paths in dataset.stars['parsed_paths']:
            secs = sorted({int(p['sector']) for p in paths if p.get('sector') is not None})
            self.star_sectors.append(secs)
        self._n_blocks_per_rank = None

    # ── epoch construction ──
    def _blocks(self, epoch: int) -> List[List[Tuple[int, int]]]:
        rng = np.random.default_rng(self.seed + epoch)
        by_sector = {}
        for i, secs in enumerate(self.star_sectors):
            if not secs:
                continue
            s = int(secs[rng.integers(len(secs))])
            by_sector.setdefault(s, []).append(i)
        blocks = []
        for s in sorted(by_sector):
            idx = np.asarray(by_sector[s])
            rng.shuffle(idx)
            n_full = len(idx) // self.block_size
            for b in range(n_full):
                chunk = idx[b * self.block_size:(b + 1) * self.block_size]
                blocks.append([(int(i), s) for i in chunk])
            # tail (< block_size) dropped this epoch
        order = rng.permutation(len(blocks))
        return [blocks[k] for k in order]

    def __iter__(self) -> Iterator[Tuple[int, int]]:
        blocks = self._blocks(self.epoch)
        per_rank = len(blocks) // self.num_replicas          # equal count on every rank
        mine = blocks[self.rank:per_rank * self.num_replicas:self.num_replicas]
        self._n_blocks_per_rank = per_rank
        for blk in mine:
            for item in blk:
                yield item

    def __len__(self) -> int:
        if self._n_blocks_per_rank is None:
            self._n_blocks_per_rank = len(self._blocks(self.epoch)) // self.num_replicas
        return self._n_blocks_per_rank * self.block_size

    def __repr__(self):
        return (f'SectorBlockSampler(block={self.block_size}, replicas={self.num_replicas}, '
                f'rank={self.rank}, stars={len(self.star_sectors)}, '
                f'sectors={len({s for ss in self.star_sectors for s in ss})})')
