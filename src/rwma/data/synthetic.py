"""Synthetic RWMA package: learnable toy data that covers edge cases.

Each view shows an LV-like ring; the angular sectors of the ring are assigned to the
regions seen in that view (from the visibility table of the ontology). A normal region
contracts inward over the cycle, a hypokinetic one less, an akinetic one does not move,
and a dyskinetic one bulges outward. The signal is therefore temporal.

Edge cases covered: a missing view, a repeated patient (two studies of one patient),
several loops of one view, fully masked labels, sparsely annotated frames, unknown fps,
a region label with a segment exception, and independent reader records. There is no
patient data.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from medai.data.registry import DATASETS
from rwma.data.base import StudySource, study_refs
from rwma.ontology import Ontology, load_ontology
from rwma.schema import (
    ABNORMAL,
    LabelSource,
    Loop,
    MotionScore,
    PhaseSource,
    ReaderLabels,
    Study,
    UnitLabels,
)

__all__ = ["SyntheticSource", "make_synthetic_studies", "render_loop"]

M = MotionScore
_AMPLITUDE = {
    M.NORMAL: 0.30,
    M.HYPOKINETIC: 0.12,
    M.AKINETIC: 0.0,
    M.DYSKINETIC: -0.10,
    M.ABNORMAL_UNGRADED: 0.0,
}


def render_loop(
    region_scores: Mapping[str, MotionScore],
    regions: list[str],
    n_frames: int,
    period: float,
    size: int,
    seed: int,
) -> np.ndarray:
    """Draw one loop as uint8 ``[T, size, size]``.

    ``regions`` are the regions seen in the view (in the order of the angular sectors). A
    region with an unknown score (MISSING / NOT_EVALUABLE) moves normally.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    cy, cx = size * 0.55, size * 0.5
    dist = np.hypot(yy - cy, (xx - cx) / 0.7)
    theta = (np.arctan2(yy - cy, xx - cx) + np.pi) / (2 * np.pi)  # [0, 1)
    sector = np.minimum((theta * len(regions)).astype(int), len(regions) - 1)
    amp = np.zeros((size, size), dtype=np.float32)
    for i, region in enumerate(regions):
        amp[sector == i] = _AMPLITUDE.get(region_scores.get(region, M.NORMAL), 0.30)
    r0 = size * 0.30
    phase = rng.uniform(0, 2 * np.pi)
    frames = np.empty((n_frames, size, size), dtype=np.uint8)
    for t in range(n_frames):
        contraction = 0.5 * (1 - np.cos(2 * np.pi * t / period + phase))
        radius = r0 * (1 - amp * contraction)
        ring = np.abs(dist - radius) < 1.8
        img = (
            rng.normal(20, 8, (size, size))
            + ring * 170
            + rng.normal(0, 15, (size, size))
        )
        frames[t] = np.clip(img, 0, 255).astype(np.uint8)
    return frames


class SyntheticSource(StudySource):
    """Generate the frames deterministically from the loop identifier."""

    # 2: the fingerprint contains all inputs that affect the drawing
    version = "2"

    def __init__(self, onto: Ontology, size: int) -> None:
        super().__init__("rwma_synthetic")
        self.onto, self.size = onto, size

    def read_frames(self, study: Study, loop: Loop) -> np.ndarray:
        regions = sorted(self.onto.visible_units("regions7", loop.view))
        scores = _region_truth(self.onto, study)
        seed = int(loop.quality["render_seed"])
        return render_loop(
            scores, regions, loop.n_frames, loop.quality["period"], self.size, seed
        )

    def fingerprint(self, loop: Loop) -> dict:
        """Inputs that determine the drawing: size, frame count, period, seed and the regions
        seen (view and ontology). Region scores are drawn from the same random stream as the
        seed, before it: a study whose scores change also gets a different seed."""
        return {
            "loop_id": loop.loop_id,
            "render_seed": loop.quality["render_seed"],
            "size": self.size,
            "n_frames": loop.n_frames,
            "period": loop.quality["period"],
            "view": loop.view,
            "ontology": self.onto.id,
        }


def _region_truth(onto: Ontology, study: Study) -> dict[str, MotionScore]:
    """Region scores used for drawing, including the segment exceptions."""
    lab = study.labels
    if lab.exceptions:
        seg = onto.project(lab.values, lab.scheme, lab.exception_scheme, lab.exceptions)
        return onto.aggregate(
            {u: s for u, (s, _) in seg.items()}, lab.exception_scheme, "regions7"
        )
    return dict(lab.values)


def make_synthetic_studies(
    onto: Ontology,
    n_patients: int = 24,
    views: tuple[str, ...] = ("A4C", "A2C", "A3C"),
    abnormal_prob: float = 0.3,
    seed: int = 0,
) -> list[Study]:
    """List of synthetic studies with the edge cases at deterministic places."""
    rng = np.random.default_rng(seed)
    regions = list(onto.units["regions7"])
    graded = [M.HYPOKINETIC, M.AKINETIC, M.AKINETIC, M.DYSKINETIC]
    studies: list[Study] = []
    for p in range(n_patients):
        pid = f"syn{p:03d}"
        n_studies = 2 if p % 11 == 3 else 1  # repeated patient
        for s in range(n_studies):
            sid = f"{pid}-s{s + 1}"
            values = {
                r: (
                    graded[rng.integers(len(graded))]
                    if rng.random() < abnormal_prob
                    else M.NORMAL
                )
                for r in regions
            }
            exceptions: dict[str, MotionScore] = {}
            if p % 7 == 2:  # normal region with a single segment exception
                values["Apex"] = M.NORMAL
                exceptions["13"] = M.HYPOKINETIC
            if p % 13 == 5:  # fully masked labels
                values = {
                    r: (M.MISSING if i % 2 else M.NOT_EVALUABLE)
                    for i, r in enumerate(regions)
                }
            labels = UnitLabels(
                scheme="regions7",
                values=values,
                source=LabelSource.SYNTHETIC,
                mapping_version="synthetic@v1",
                exception_scheme="ase17" if exceptions else None,
                exceptions=exceptions,
            )
            loops: list[Loop] = []
            for v, view in enumerate(views):
                if p % 5 == 1 and view == views[-1]:  # missing view
                    continue
                n_loops = (
                    2 if (p % 6 == 4 and v == 0) else 1
                )  # two loops of the same view
                for k in range(n_loops):
                    n_frames = int(rng.integers(30, 61))
                    period = float(rng.uniform(18, 28))
                    labeled: tuple[int, ...] = ()
                    if p % 4 == 0:  # sparse annotation: two frames
                        labeled = (0, int(period // 2))
                    loops.append(
                        Loop(
                            loop_id=f"{sid}-{view}-{k + 1}",
                            view=view,
                            n_frames=n_frames,
                            fps=None if p % 3 == 0 else 50.0,  # unknown fps
                            ed_frames=(0,),
                            es_frames=(int(period // 2),),
                            phase_source=PhaseSource.DERIVED,
                            labeled_frames=labeled,
                            quality={
                                "render_seed": int(rng.integers(2**31)),
                                "period": period,
                            },
                        )
                    )
            readers = tuple(
                ReaderLabels(
                    reader_id=f"R{r + 1}",
                    labels=UnitLabels(
                        scheme="regions7",
                        values={
                            u: (
                                M.NORMAL
                                if (sc in ABNORMAL and rng.random() < 0.2)
                                else sc
                            )
                            for u, sc in values.items()
                        },
                        source=LabelSource.READER,
                        mapping_version="synthetic@v1",
                    ),
                )
                for r in range(2)
            )
            studies.append(
                Study(
                    source="rwma_synthetic",
                    patient_id=pid,
                    study_id=sid,
                    loops=tuple(loops),
                    labels=labels,
                    readers=readers,
                    raw_labels={"regions7": {k: v.value for k, v in values.items()}},
                )
            )
    return studies


@DATASETS.register("rwma_synthetic")
def build_rwma_synthetic(data_cfg):
    """medai adapter: ``data.params`` -> n_patients, abnormal_prob, seed, native_size."""
    p = data_cfg.params
    onto = load_ontology(p.get("ontology", "rwma-anatomy@v1"))
    studies = make_synthetic_studies(
        onto,
        n_patients=int(p.get("n_patients", 24)),
        views=tuple(p.get("views", ("A4C", "A2C", "A3C"))),
        abnormal_prob=float(p.get("abnormal_prob", 0.3)),
        seed=int(p.get("seed", 0)),
    )
    return study_refs(studies), SyntheticSource(onto, int(p.get("native_size", 64)))
