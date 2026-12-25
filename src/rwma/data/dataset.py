"""Torch dataset: study -> multi-view clip tensors + masks.

One sample::

    clips      uint8 [V, T, S, S]   views in the order of ``views`` in the config
    view_mask  bool  [V]            whether the view is present
    time_mask  bool  [V, T]         frames that are not padding
    labels     int64 [U]            -1 = not used in the loss
    label_mask bool  [U]            view present ∧ unit visible ∧ label valid

If there are several loops of one view, evaluation always takes the first loop (sorted
by identifier); in training, ``loop_policy: random_train`` picks one at random.
Frame selection is index based.

With ``train_frame_order: shuffled``, the non-padding frames of every view of a training
example are shuffled with a new permutation. It is drawn from the generator of the
example after all views have been sampled; padding stays at the end. No extra number is
drawn from torch, so the selected loops and frames, the temporal jitter, the batch order
and the augmentation are those of training on ordered frames.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from medai.data.base import SampleRef
from rwma.config import ClipConfig
from rwma.data.base import StudySource
from rwma.spec import TaskSpec

__all__ = ["RwmaDataset", "rwma_collate", "sample_indices"]


def sample_indices(
    n_total: int,
    clip: ClipConfig,
    labeled: tuple[int, ...] = (),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """At most ``clip.n_frames`` indices (ascending) from a loop of ``n_total`` frames."""
    t = clip.n_frames
    lo, hi = 0, n_total  # [lo, hi)
    if clip.sampling == "labeled_span" and labeled:
        lo, hi = min(labeled), max(labeled) + 1
    if clip.sampling == "window":
        span = (t - 1) * clip.stride + 1
        if n_total <= span:
            return np.arange(0, n_total, clip.stride)[:t]
        start = (
            int(rng.integers(0, n_total - span + 1))
            if rng is not None and clip.temporal_jitter
            else (n_total - span) // 2
        )
        return start + np.arange(t) * clip.stride
    length = hi - lo
    if length <= t:
        return np.arange(lo, hi)
    step = length / t
    offset = (
        rng.uniform(0, step) if rng is not None and clip.temporal_jitter else step / 2
    )
    return np.minimum(lo + np.floor(np.arange(t) * step + offset).astype(int), hi - 1)


class RwmaDataset(Dataset):
    def __init__(
        self,
        refs: list[SampleRef],
        source: StudySource,
        spec: TaskSpec,
        size: int,
        train: bool,
    ) -> None:
        self.refs, self.source, self.spec = list(refs), source, spec
        self.size, self.train = size, train

    def __len__(self) -> int:
        return len(self.refs)

    def _rng(self) -> np.random.Generator | None:
        """In training, seeded from torch's RNG: deterministic with seed_everything and the
        DataLoader worker seeds, different in each epoch; None in evaluation."""
        if not self.train:
            return None
        return np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))

    def __getitem__(self, index: int) -> dict:
        ref = self.refs[index]
        study = self.source(ref)
        spec, clip = self.spec, self.spec.cfg.clip
        rng = self._rng()
        n_views, t, s = len(spec.views), clip.n_frames, self.size
        clips = np.zeros((n_views, t, s, s), dtype=np.uint8)
        view_mask = np.zeros(n_views, dtype=bool)
        time_mask = np.zeros((n_views, t), dtype=bool)
        loop_ids: list[str | None] = []
        for vi, view in enumerate(spec.views):
            loops = study.loops_for(view)
            if not loops:
                loop_ids.append(None)
                continue
            pick = 0
            if rng is not None and spec.cfg.loop_policy == "random_train":
                pick = int(rng.integers(len(loops)))
            loop = loops[pick]
            frames = self.source.read_frames(study, loop)
            if clip.sampling == "labeled_span" and not loop.labeled_frames:
                raise ValueError(
                    f"{loop.loop_id}: sampling is 'labeled_span' but the loop has no labeled frames"
                )
            idx = sample_indices(frames.shape[0], clip, loop.labeled_frames, rng)
            seg = np.asarray(frames[idx])
            if seg.shape[1:] != (s, s):
                raise ValueError(
                    f"{loop.loop_id}: frame size {seg.shape[1:]}, expected {s}"
                )
            clips[vi, : len(idx)] = seg
            time_mask[vi, : len(idx)] = True
            view_mask[vi] = True
            loop_ids.append(loop.loop_id)
        if rng is not None and spec.cfg.train_frame_order == "shuffled":
            for vi, n in enumerate(time_mask.sum(axis=1)):  # n = 0 without the view
                clips[vi, :n] = clips[vi, rng.permutation(n)]

        labels, valid = spec.encode_labels(study)
        label_mask = valid & spec.visible_any(view_mask)
        labels = np.where(label_mask, labels, -1)
        return {
            "clips": clips,
            "view_mask": view_mask,
            "time_mask": time_mask,
            "labels": labels,
            "label_mask": label_mask,
            "meta": {
                "patient_id": study.patient_id,
                "study_id": study.study_id,
                "loops": loop_ids,
            },
        }


def rwma_collate(items: list[dict]) -> dict:
    out = {
        key: torch.as_tensor(np.stack([it[key] for it in items]))
        for key in ("clips", "view_mask", "time_mask", "labels", "label_mask")
    }
    out["meta"] = [it["meta"] for it in items]
    return out
