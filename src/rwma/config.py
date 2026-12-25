"""Config of the RWMA task (``task_params``) and its validation.

Example::

    task: rwma
    task_params:
      anatomy:
        ontology: rwma-anatomy@v1
        label_scheme: segrwma18      # if empty, the level the dataset adapter declares
        train_scheme: regions7
        eval_schemes: [regions7]
        output_map: ase17
        aggregation: any_abnormal
        min_coverage: 1.0
      views: [A4C, A2C, A3C]
      grading: binary
      clip: {n_frames: 16, sampling: uniform}

The rules are checked when the config is loaded, without touching the data:

* ``train_scheme`` must be derivable from the label level, and every ``eval_schemes``
  entry from ``train_scheme``, by aggregation; an underivable scheme is an error.
* ``output_map`` must be projectable onto ``train_scheme`` (finer view).
* Views must have their visibility defined in the ontology; every ``train_scheme``
  unit must be seen in at least one selected view (``allow_unseen_units`` relaxes
  this explicitly).
* ``exclude_loops`` maps a loop identifier to a reason; the presence of the
  identifiers in the data is checked when the data is built.
* ``order_control: true`` turns the task into the positive control
  (``rwma.order_control``): it requires binary grading and at least two frames. When
  off (default) it is not written to the config or the task identity, so the task
  identity of the main runs does not change.
* ``train_frame_order: shuffled`` trains the model on shuffled frames
  (``rwma.data.dataset``, ``rwma.task``): it requires at least two frames and cannot be
  combined with ``order_control``. ``original`` (default) is not written to the config
  or the task identity either.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

from rwma.grading import Grading, get_grading
from rwma.ontology import AGGREGATIONS, Ontology, OntologyError, load_ontology

__all__ = ["AnatomyConfig", "ClipConfig", "RwmaTaskConfig", "parse_task_params"]


def _build(cls, raw: dict[str, Any] | None, where: str):
    raw = dict(raw or {})
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}")
    return cls(**raw)


@dataclass
class AnatomyConfig:
    ontology: str = "rwma-anatomy@v1"
    label_scheme: str | None = None
    train_scheme: str = "regions7"
    eval_schemes: list[str] = field(default_factory=lambda: ["regions7"])
    # Reported primary level; if empty, the first of eval_schemes. Fix it in the
    # analysis spec before seeing results.
    primary_scheme: str | None = None
    output_map: str | None = "ase17"
    aggregation: str = "any_abnormal"
    min_coverage: float = 1.0
    # Training label of a region marked with an exception:
    # any_abnormal = union of the segments including exceptions (primary);
    # region_score = the region score written by the expert, the exception only shows in
    # the segment map (sensitivity analysis).
    exception_policy: str = "any_abnormal"


@dataclass
class ClipConfig:
    n_frames: int = 16
    # uniform: evenly spaced over the clip | labeled_span: the labeled frame range |
    # window: consecutive frames (stride), random start in training
    sampling: str = "uniform"
    stride: int = 2
    temporal_jitter: bool = True  # training only


@dataclass
class RwmaTaskConfig:
    anatomy: AnatomyConfig = field(default_factory=AnatomyConfig)
    views: list[str] = field(default_factory=lambda: ["A4C", "A2C", "A3C"])
    grading: str = "binary"
    clip: ClipConfig = field(default_factory=ClipConfig)
    loop_policy: str = "first"  # first | random_train (random loop in training)
    class_weights: str = "none"  # none | balanced (from the training split only)
    augment: dict[str, float] = field(default_factory=lambda: {"intensity": 0.1})
    cache: dict[str, Any] = field(default_factory=dict)
    allow_unseen_units: bool = False
    # No threshold in evaluation (argmax); a threshold may only be derived from
    # training/development data.
    bootstrap_seed: int = 0
    # Public dataset results are exploratory; this is noted in the report.
    exploratory: bool = True
    # Definition of descriptive subgroups: name -> {quality: <loop.quality key>,
    # equals: <value>}. A patient with a matching loop in the task's views is in the
    # group; membership goes into the run record, and ``subgroups`` in the analysis
    # definition uses these names.
    report_groups: dict[str, dict[str, Any]] = field(default_factory=dict)
    # true: a study without a loop for one of the task's views is removed when the data
    # is built; the removed patients go into the run record.
    require_all_views: bool = False
    # Loops removed when the data is built: loop identifier -> reason (e.g. files that
    # hold a label mask instead of an image, or copy another patient's video). Each
    # identifier must occur in exactly one loop; a study with no loop left is removed
    # too. Removals go into the run record; require_all_views applies afterwards.
    exclude_loops: dict[str, str] = field(default_factory=dict)
    # Positive control: if true, the task is not RWMA but whether a clip is ordered or
    # shuffled. Each study gives two examples (ordered and shuffled); the label is a
    # single unit (frame_order). Splitting and stratification still use the RWMA labels.
    order_control: bool = False
    # Frame order in training: original | shuffled (training clips get a new permutation
    # at every draw, validation clips the fixed one of shuffle_seed 0). The order in the
    # test evaluation does not depend on it (evaluation option frame_order, rwma.task).
    train_frame_order: str = "original"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if not d["order_control"]:
            del d["order_control"]  # when off, the task identity does not change
        if d["train_frame_order"] == "original":
            del d["train_frame_order"]  # same rule
        return d


EXCEPTION_POLICIES = ("any_abnormal", "region_score")
_SAMPLING = {"uniform", "labeled_span", "window"}
_LOOP_POLICIES = {"first", "random_train"}
_CLASS_WEIGHTS = {"none", "balanced"}
_TRAIN_FRAME_ORDERS = ("original", "shuffled")


def parse_task_params(raw: dict[str, Any]) -> tuple[RwmaTaskConfig, Ontology, Grading]:
    """Validate the ``task_params`` dictionary and turn it into a typed config."""
    raw = dict(raw or {})
    anatomy = _build(AnatomyConfig, raw.pop("anatomy", None), "task_params.anatomy")
    clip = _build(ClipConfig, raw.pop("clip", None), "task_params.clip")
    cfg = _build(RwmaTaskConfig, raw, "task_params")
    cfg.anatomy, cfg.clip = anatomy, clip

    onto = load_ontology(anatomy.ontology)
    grading = get_grading(cfg.grading)
    a = anatomy
    if a.aggregation not in AGGREGATIONS:
        raise OntologyError(
            f"unknown aggregation rule {a.aggregation!r}; defined: "
            f"{sorted(AGGREGATIONS)}"
        )
    if not 0.0 < a.min_coverage <= 1.0:
        raise ValueError("anatomy.min_coverage must be in (0, 1]")
    if a.exception_policy not in EXCEPTION_POLICIES:
        raise ValueError(
            f"anatomy.exception_policy must be one of {EXCEPTION_POLICIES}"
        )
    if a.label_scheme is not None:
        onto.require_derivable(a.label_scheme, a.train_scheme, "train_scheme")
    if not a.eval_schemes:
        raise ValueError("anatomy.eval_schemes must contain at least one scheme")
    for scheme in a.eval_schemes:
        onto.require_derivable(a.train_scheme, scheme, "eval_schemes")
    if a.primary_scheme is None:
        a.primary_scheme = a.eval_schemes[0]
    elif a.primary_scheme not in a.eval_schemes:
        raise ValueError(
            "anatomy.primary_scheme must be in eval_schemes (the projected map cannot be the "
            "primary level; it repeats the regional results)"
        )
    if a.output_map is not None:
        onto.require_derivable(a.output_map, a.train_scheme, "output_map")

    if not cfg.views or len(set(cfg.views)) != len(cfg.views):
        raise ValueError("views must not be empty or contain duplicates")
    seen: set[str] = set()
    for view in cfg.views:
        seen |= onto.visible_units(a.train_scheme, view)
    unseen = sorted(set(onto.units[a.train_scheme]) - seen)
    if unseen and not cfg.allow_unseen_units:
        raise ValueError(
            f"{a.train_scheme} units {unseen} are not seen in the selected views {cfg.views}; "
            "add a view or set allow_unseen_units: true"
        )

    if clip.n_frames < 1 or clip.stride < 1:
        raise ValueError("clip.n_frames and clip.stride must be >= 1")
    if clip.sampling not in _SAMPLING:
        raise ValueError(f"clip.sampling must be one of {sorted(_SAMPLING)}")
    if cfg.loop_policy not in _LOOP_POLICIES:
        raise ValueError(f"loop_policy must be one of {sorted(_LOOP_POLICIES)}")
    if cfg.class_weights not in _CLASS_WEIGHTS:
        raise ValueError(f"class_weights must be one of {sorted(_CLASS_WEIGHTS)}")
    if not isinstance(cfg.require_all_views, bool):
        raise ValueError("require_all_views must be true or false")
    if not isinstance(cfg.order_control, bool):
        raise ValueError("order_control must be true or false")
    if cfg.order_control:
        if grading.n_classes != 2:
            raise ValueError(
                "order_control is a binary task (ordered / shuffled); grading must be binary"
            )
        if clip.n_frames < 2:
            raise ValueError(
                "order_control needs at least two frames (clip.n_frames >= 2)"
            )
    if cfg.train_frame_order not in _TRAIN_FRAME_ORDERS:
        raise ValueError(f"train_frame_order must be one of {_TRAIN_FRAME_ORDERS}")
    if cfg.train_frame_order == "shuffled":
        if cfg.order_control:
            raise ValueError(
                "train_frame_order: shuffled cannot be combined with order_control "
                "(the ordered examples of the positive control would be shuffled too)"
            )
        if clip.n_frames < 2:
            raise ValueError(
                "train_frame_order: shuffled needs at least two frames (clip.n_frames >= 2)"
            )
    if not isinstance(cfg.exclude_loops, dict) or not all(
        isinstance(k, str) and k and isinstance(v, str) and v.strip()
        for k, v in cfg.exclude_loops.items()
    ):
        raise ValueError(
            "exclude_loops must be a dictionary loop identifier -> non-empty reason"
        )
    if not isinstance(cfg.report_groups, dict):
        raise ValueError("report_groups must be a dictionary name -> {quality, equals}")
    for name, rule in cfg.report_groups.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(rule, dict)
            or set(rule) != {"quality", "equals"}
            or not isinstance(rule["quality"], str)
            or not rule["quality"]
            or not isinstance(rule["equals"], str | int | float | bool)
        ):
            raise ValueError(
                f"report_groups.{name}: expected {{quality: <key>, equals: <value>}}"
            )
    return cfg, onto, grading
