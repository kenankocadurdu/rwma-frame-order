#!/usr/bin/env python3
"""Where in the image is the frame order read? The order models with masked regions.

    python scripts/mask_regions.py hmcqu

Scores the trained models of the experiment ``order`` (positive control) again with a
part of every frame set to black. Nothing is retrained. The mask of a clip is the same
in all its frames, so the mask itself says nothing about the order.

``full``
    The input as it is. It must give the stored predictions, or the script stops.
``lower_quarter_masked``
    The lower quarter of the cropped image is black: the ECG trace with its moving
    marker, and the bottom of the heart image.
``lower_quarter_only``
    Everything else is black.
``trace_masked`` (HMC-QU)
    Pixels that are colored in one of the 16 frames, and a margin of one pixel, are
    black: the colored ECG trace. Patients with a color-mapped video leave this
    comparison; ``full_trace_patients`` is ``full`` for the remaining patients. The
    SegRWMA images are gray, so they have no such arm.

If the AUROC stays high without a region, the order can also be read elsewhere. A drop
has more than one possible reason: masked input was not seen in training, and the lower
quarter also shows a part of the heart.

Writes ``runs/<dataset>/analysis/masked_regions/``: ``summary.csv`` (AUROC with CI, the
difference from the full input with a paired CI, macro-F1, errors), ``predictions.csv``
and ``info.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
import torch

from medai.evaluate.evaluator import load_run_config
from medai.plugins import load_plugins
from medai.reproducibility import seed_everything, sha256_file
from medai.splits import SplitManifest, partition_refs
from medai.tasks import build_task
from reproduce import ROOT, cells, finished_runs, load, run_folder
from rwma import stats
from rwma.data.base import StudySource
from rwma.data.cache import FrameCache
from rwma.data.dataset import sample_indices
from rwma.data.hmcqu import COLOR_TOL
from rwma.data.preprocess import preprocess_frames
from rwma.order_control import order_prediction_rows

EXPERIMENT = "order"
LOWER = 0.25  # share of the crop height
COLOR_MAP = 0.03  # more colored pixels in the crop: a color map, not a trace
MAX_DIFFERENCE = {"cuda": 1e-6, "cpu": 1e-3}  # full input against stored predictions
RESAMPLES, SEED = 2000, 0
KEYS = ["patient_id", "study_id", "unit"]
ARMS = [
    "full",
    "lower_quarter_masked",
    "lower_quarter_only",
    "full_trace_patients",
    "trace_masked",
]
Masks = dict[str, np.ndarray]


class MaskedSource(StudySource):
    """Reads from the cache and sets the masked pixels of a loop to black."""

    def __init__(self, cache: FrameCache, masks: Masks) -> None:
        super().__init__(cache.dataset)
        self.cache, self.masks = cache, masks

    def __call__(self, ref):
        return self.cache(ref)

    def read_frames(self, study, loop):
        frames = np.array(self.cache.read_frames(study, loop))
        frames[:, self.masks[loop.loop_id]] = 0
        return frames


def lower_quarter(transform: dict) -> np.ndarray:
    """True below three quarters of the crop height; the padding is black anyway."""
    y0, y1 = transform["crop_yx"][:2]
    start = transform["pad_top_left"][0] + (1 - LOWER) * (y1 - y0)
    mask = np.zeros((transform["size"],) * 2, dtype=bool)
    mask[int(start * transform["scale"]) :] = True
    return mask


def trace(rgb: np.ndarray, transform: dict) -> np.ndarray | None:
    """True where one of the frames ``[T, H, W, 3]`` is colored, plus one pixel around it;
    None if so much is colored that it must be a color map."""
    y0, y1, x0, x1 = transform["crop_yx"]
    colored = (np.ptp(rgb[:, y0:y1, x0:x1], axis=3) > COLOR_TOL).any(axis=0)
    if colored.mean() > COLOR_MAP:
        return None
    image = colored[None].astype(np.uint8) * 255
    small = preprocess_frames(image, transform["size"], crop="none")[0][0] > 0
    return cv2.dilate(small.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def rgb_frames(path: str, indices: np.ndarray) -> np.ndarray:
    wanted = {int(i) for i in indices}
    with av.open(path) as box:
        frames = {
            i: frame.to_ndarray(format="rgb24")
            for i, frame in enumerate(box.decode(box.streams.video[0]))
            if i in wanted
        }
    return np.stack([frames[int(i)] for i in indices])


def build_masks(
    task, refs, cache: FrameCache, colored: bool
) -> tuple[dict[str, Masks], set[str]]:
    """Masks by arm and loop; the second value are the patients with a color map."""
    masks: dict[str, Masks] = {a: {} for a in ARMS[:3]}
    if colored:
        masks["trace_masked"] = {}
    left_out: set[str] = set()
    for ref in refs:
        study = ref.payload
        for view in task.spec.views:
            for loop in study.loops_for(view)[:1]:  # the loop that the model sees
                key, transform = loop.loop_id, cache.transform(loop.loop_id)
                lower = lower_quarter(transform)
                masks["full"][key] = np.zeros_like(lower)
                masks["lower_quarter_masked"][key] = lower
                masks["lower_quarter_only"][key] = ~lower
                if not colored:
                    continue
                mask = None
                if not loop.quality["colorized"]:
                    n_frames = len(cache.read_frames(study, loop))
                    seen = sample_indices(n_frames, task.spec.cfg.clip)
                    mask = trace(rgb_frames(loop.path, seen), transform)
                if mask is None:
                    left_out.add(study.patient_id)
                    mask = np.zeros_like(lower)
                masks["trace_masked"][key] = mask
    return masks, left_out


def open_run(run: Path):
    """Task, sample references and frame cache of a finished run."""
    cfg = load_run_config(run)
    load_plugins(cfg.plugins)
    task = build_task(cfg)
    task.set_eval_options({})
    refs, cache = task.build_data()
    if not isinstance(cache, FrameCache):
        raise SystemExit("task_params.cache must be enabled")
    return task, refs, cache


def input_identity(task, refs, cache: FrameCache) -> tuple:
    """Runs with the same value share their masks."""
    return str(cache.dir), task.cfg.task_params["clip"], len(refs)


def trained_model(run: Path, task, refs, device: str):
    """Selected model of a run, and the references of its test split."""
    recorded = json.loads((run / "summary.json").read_text())["best_checkpoint_sha256"]
    if sha256_file(run / "best.pt") != recorded:
        raise SystemExit(f"{run}: the checkpoint is not the one that was trained")
    seed_everything(task.cfg.seed)
    split = SplitManifest.load(run / "split_manifest.json")
    test = partition_refs(refs, split)["test"]
    model = task.build_model()
    state = torch.load(run / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval(), test


@torch.no_grad()
def predict(
    run: Path, task, refs, cache: FrameCache, masks: dict[str, Masks], device: str
) -> pd.DataFrame:
    """Prediction rows of the test split of a run for every arm."""
    model, test = trained_model(run, task, refs, device)
    tables = []
    for arm, arm_masks in masks.items():
        loader = task._loader(test, MaskedSource(cache, arm_masks), train=False)
        out = task._predict(model, loader, device)[0]
        tables.append(order_prediction_rows(out, test, task.grading).assign(arm=arm))
    table = pd.concat(tables, ignore_index=True)

    stored = pd.read_csv(run / "eval" / "predictions.csv", dtype={"patient_id": str})
    a = table[table["arm"] == "full"].set_index(KEYS)["p_abnormal"].sort_index()
    b = stored.set_index(KEYS)["p_abnormal"].sort_index()
    if not a.index.equals(b.index):
        raise SystemExit(f"{run}: the test samples are not those of the evaluation")
    difference = float(np.abs(a.to_numpy() - b.to_numpy()).max())
    if difference > MAX_DIFFERENCE[device]:
        raise SystemExit(
            f"{run}: the full input differs from the stored predictions by {difference:.1e}"
        )
    return table


def summarize(table: pd.DataFrame, left_out: set[str]) -> pd.DataFrame:
    """AUROC, macro-F1 and AUROC difference from the full input, by model and arm."""
    rows = []
    for model, group in table.groupby("model", sort=False):
        arms = {a: g.reset_index(drop=True) for a, g in group.groupby("arm")}
        if "trace_masked" in arms:
            for name, source in (
                ("full_trace_patients", "full"),
                ("trace_masked", "trace_masked"),
            ):
                kept = arms[source][~arms[source]["patient_id"].isin(left_out)]
                arms[name] = kept.reset_index(drop=True)
        for arm in [a for a in ARMS if len(arms.get(a, ()))]:
            data = arms[arm]
            auroc = stats.cluster_bootstrap(
                data, stats.auroc, n_resamples=RESAMPLES, seed=SEED
            )
            row = {
                "model": model,
                "arm": arm,
                "patients": data["patient_id"].nunique(),
                "samples": len(data),
                "auroc": auroc.point,
                "auroc_ci_low": auroc.lo,
                "auroc_ci_high": auroc.hi,
                "macro_f1": stats.pooled_macro_f1(data),
                "errors": int((data["y_true"] != data["y_pred"]).sum()),
            }
            if not arm.startswith("full"):
                full = arms["full_trace_patients" if arm == "trace_masked" else "full"]
                d = stats.paired_cluster_bootstrap(
                    full, data, stats.auroc, n_resamples=RESAMPLES, seed=SEED
                )
                row.update(diff=d["diff"], diff_ci_low=d["lo"], diff_ci_high=d["hi"])
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", choices=["hmcqu", "segrwma"])
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", choices=list(MAX_DIFFERENCE), default="cuda")
    args = parser.parse_args()
    out = args.runs / args.dataset / "analysis" / "masked_regions"
    if (out / "summary.csv").exists():
        raise SystemExit(f"finished: {out}")
    base, experiments = load(args.dataset)
    done = finished_runs(run_folder(args.runs, args.dataset, EXPERIMENT))
    wanted = list(cells(base, experiments[EXPERIMENT]))
    missing = [c for c in wanted if c not in done]
    if missing:
        raise SystemExit(f"{len(missing)} runs of the experiment {EXPERIMENT} missing")

    tables, masks, left_out, seen = [], None, set(), None
    for cell in wanted:
        task, refs, cache = open_run(done[cell])
        identity = input_identity(task, refs, cache)
        if masks is None:  # data, clip and cache are the same in all runs
            masks, left_out = build_masks(task, refs, cache, args.dataset == "hmcqu")
            seen = identity
        elif identity != seen:
            raise SystemExit("the runs differ in cache or clip settings")
        table = predict(done[cell], task, refs, cache, masks, args.device)
        tables.append(table.assign(model=cell[0], seed=cell[1], fold=cell[2]))
        print(f"{args.dataset} {cell[0]} fold {cell[2]} done", flush=True)

    table = pd.concat(tables, ignore_index=True)
    summary = summarize(table, left_out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "predictions.csv", index=False)
    info = {
        "lower_share": LOWER,
        "color_map_threshold": COLOR_MAP,
        "patients_without_trace_arm": len(left_out),
        "mean_masked_share": {
            arm: float(np.mean([m.mean() for m in by_loop.values()]))
            for arm, by_loop in masks.items()
        },
        "device": args.device,
        "torch": torch.__version__,
    }
    (out / "info.json").write_text(json.dumps(info, indent=2))
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
