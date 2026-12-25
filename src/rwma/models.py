"""Multi-view unit classifiers.

Input: ``views: dict[str, Tensor[B, T, C, H, W]]``, ``view_mask [B, V]``,
``time_mask [B, V, T]``. Output: logits per unit ``[B, U, K]``; probabilities are
``softmax(-1)``. The view list and the numbers of units and classes come from the
config.

The frame-encoder models share the frame encoder, the view fusion and the head;
only the reduction of the time dimension differs. The primary controlled pair is
``rwma_mv_pool`` (order-free mean) and ``rwma_mv_gru`` (order-sensitive GRU);
``rwma_mv_frame`` is the single-frame lower bound. To add an architecture,
register a factory and select its name in the config; the trainer and the
statistics code do not change.

The frame encoder is also a parameter: ``encoder: small_cnn`` or any architecture
in the torchvision catalog (``resnet18``, ``efficientnet_b0``,
``convnext_tiny``…); ``weights: null | imagenet | <full name>`` selects a generic
pretrained initialization. Compared models use the same encoder and
initialization.

Model with a spatio-temporal encoder: ``rwma_mv_r2plus1d`` encodes the clip of
each view as a whole with torchvision's ``r2plus1d_18`` (time is reduced inside
the encoder); ``weights: null | KINETICS400_V1``. View fusion and head have the
same structure as in the models above. Its encoder and pretraining differ, so it
is not part of the controlled pair; it is for descriptive comparison.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from medai.models.registry import MODELS

__all__ = [
    "MultiViewClipNet",
    "MultiViewUnitNet",
    "TorchvisionEncoder",
    "TorchvisionVideoEncoder",
    "build_frame_encoder",
    "fill_padding",
    "resolve_weights",
]


def _conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Small frame encoder trained from scratch."""

    def __init__(self, in_channels: int, widths: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        layers, cin = [], in_channels
        for w in widths:
            layers.append(_conv_block(cin, w))
            cin = w
        self.features = nn.Sequential(*layers)
        self.out_dim = cin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).mean(dim=(2, 3))


# normalization expected by ImageNet-pretrained torchvision models
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_HEAD_ATTRS = ("fc", "classifier", "heads", "head")


def resolve_weights(name: str, weights: str | None):
    """``null`` | ``imagenet`` (default ImageNet weights of the architecture) | full
    name (e.g. ``IMAGENET1K_V1``) -> torchvision weights object or None."""
    if weights is None:
        return None
    from torchvision.models import get_model_weights

    enum = get_model_weights(name)
    if weights == "imagenet":
        return enum.DEFAULT
    try:
        return enum[weights]
    except KeyError:
        raise ValueError(
            f"unknown weights {weights!r} for {name}; defined: "
            f"{['imagenet'] + [w.name for w in enum]}"
        ) from None


class TorchvisionEncoder(nn.Module):
    """Any classification architecture in the torchvision catalog, head removed.

    Generic pretrained weights (ImageNet) are selected by parameter. Gray frames are
    repeated to 3 channels and normalized with the ImageNet mean and std, so the
    first layer is unchanged and the pretrained weights are used as they are.
    """

    def __init__(self, name: str, in_channels: int, weights: str | None = None):
        super().__init__()
        import torchvision
        from torchvision.models import get_model, list_models

        if name not in list_models(module=torchvision.models):
            raise ValueError(f"torchvision has no classification model {name!r}")
        if in_channels not in (1, 3):
            raise ValueError("the torchvision encoder accepts 1 or 3 channels")
        w = resolve_weights(name, weights)
        net = get_model(name, weights=w)
        for attr in _HEAD_ATTRS:
            if hasattr(net, attr):
                setattr(net, attr, nn.Identity())
                break
        else:
            raise ValueError(f"{name}: classifier head not found")
        self.net, self.in_channels = net, in_channels
        self.weights_name = None if w is None else f"{type(w).__name__}.{w.name}"
        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))
        size = 224 if name.startswith(("vit", "swin", "maxvit")) else 64
        was_training = net.training
        net.eval()
        with torch.no_grad():
            self.out_dim = int(
                self.net(torch.zeros(1, 3, size, size)).flatten(1).shape[1]
            )
        net.train(was_training)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        x = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)
        return self.net(x).flatten(1)


def build_frame_encoder(
    name: str, in_channels: int, weights: str | None = None
) -> nn.Module:
    """``small_cnn`` or the name of any architecture in the torchvision catalog."""
    if name == "small_cnn":
        if weights is not None:
            raise ValueError("small_cnn does not support pretrained weights")
        return SmallCNN(in_channels)
    return TorchvisionEncoder(name, in_channels, weights)


class MaskedMeanPool(nn.Module):
    """Order-free time reduction: mean of the valid frames."""

    def __init__(self, dim: int):
        super().__init__()
        self.out_dim = dim

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = mask.unsqueeze(-1).to(x.dtype)
        return (x * w).sum(1) / w.sum(1).clamp_min(1.0)


class MaskedGRU(nn.Module):
    """Order-sensitive time reduction: bidirectional GRU + mean of the valid steps.

    Padding frames are assumed to be at the end (the dataset produces them so).
    """

    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.out_dim = 2 * hidden

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lengths = mask.sum(1).clamp_min(1).cpu()
        packed = pack_padded_sequence(
            x.float(), lengths, batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        w = mask.unsqueeze(-1).to(out.dtype)
        return (out * w).sum(1) / w.sum(1).clamp_min(1.0)


class FirstFrame(nn.Module):
    """Single-frame lower bound: only the first valid frame of each view.

    If the data has no ED index (e.g. SegRWMA), this is the first sampled frame. The
    other frames are not encoded (``select``).
    """

    def __init__(self, dim: int):
        super().__init__()
        self.out_dim = dim

    @staticmethod
    def select(valid: torch.Tensor) -> torch.Tensor:
        return valid & (valid.cumsum(dim=-1) == 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = mask.unsqueeze(-1).to(x.dtype)
        return (x * w).sum(1)


class MultiViewUnitNet(nn.Module):
    """Frame encoder -> time reduction per view -> view fusion -> unit head.

    Fusion: the features of each view are multiplied by the presence mask and
    concatenated in a fixed view order, followed by the presence mask; a missing view
    has zero features. Only the present (view, frame) pairs are encoded.
    """

    def __init__(
        self,
        views: list[str],
        num_units: int,
        num_classes: int,
        in_channels: int = 1,
        encoder: str = "small_cnn",
        weights: str | None = None,
        temporal: str = "mean",
        gru_hidden: int = 128,
        head_hidden: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.views, self.num_units, self.num_classes = (
            list(views),
            num_units,
            num_classes,
        )
        self.encoder = build_frame_encoder(encoder, in_channels, weights)
        d = self.encoder.out_dim
        if temporal == "mean":
            self.temporal = MaskedMeanPool(d)
        elif temporal == "gru":
            self.temporal = MaskedGRU(d, gru_hidden)
        elif temporal == "first":
            self.temporal = FirstFrame(d)
        else:
            raise ValueError(f"unknown temporal {temporal!r}")
        fused = len(self.views) * (self.temporal.out_dim + 1)
        self.head = nn.Sequential(
            nn.Linear(fused, head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_units * num_classes),
        )

    def forward(
        self,
        views: dict[str, torch.Tensor],
        view_mask: torch.Tensor,
        time_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.stack([views[v] for v in self.views], dim=1)  # [B, V, T, C, H, W]
        b, v, t = x.shape[:3]
        valid = time_mask & view_mask.unsqueeze(-1)  # [B, V, T]
        if hasattr(self.temporal, "select"):
            valid = self.temporal.select(valid)
        feats = x.new_zeros(b, v, t, self.encoder.out_dim, dtype=torch.float32)
        if valid.any():
            enc = self.encoder(x[valid])  # [N, D], present frames only
            feats = feats.to(enc.dtype)
            feats[valid] = enc
        per_view = self.temporal(feats.flatten(0, 1), valid.flatten(0, 1))  # [B*V, D']
        per_view = per_view.view(b, v, -1) * view_mask.unsqueeze(-1).to(per_view.dtype)
        fused = torch.cat(
            [per_view, view_mask.unsqueeze(-1).to(per_view.dtype)], dim=-1
        )
        logits = self.head(fused.flatten(1))
        return logits.view(b, self.num_units, self.num_classes)


def _factory(temporal: str):
    def build(
        in_channels: int, num_classes: int, num_units: int, views: list[str], **params
    ):
        return MultiViewUnitNet(
            views=views,
            num_units=num_units,
            num_classes=num_classes,
            in_channels=in_channels,
            temporal=temporal,
            **params,
        )

    return build


MODELS.register("rwma_mv_pool")(_factory("mean"))
MODELS.register("rwma_mv_gru")(_factory("gru"))
MODELS.register("rwma_mv_frame")(_factory("first"))


# ------------------------------------------------ spatio-temporal encoder
def _head_in_features(head: nn.Module) -> int:
    """Input size of a classifier head (Linear, Conv3d or a module containing them)."""
    if isinstance(head, nn.Linear):
        return head.in_features
    if isinstance(head, nn.Conv3d):
        return head.in_channels
    layers = [m for m in head.modules() if isinstance(m, nn.Linear | nn.Conv3d)]
    if not layers:
        raise ValueError(f"{type(head).__name__}: input size of the head not found")
    first = layers[0]
    return first.in_features if isinstance(first, nn.Linear) else first.in_channels


def resolve_video_weights(name: str, weights: str | None):
    """``null`` | full name (e.g. ``KINETICS400_V1``) -> torchvision weights object or
    None. There is no alias such as ``imagenet``: video weights are chosen by name."""
    if weights is None:
        return None
    from torchvision.models import get_model_weights

    enum = get_model_weights(name)
    try:
        return enum[weights]
    except KeyError:
        raise ValueError(
            f"unknown weights {weights!r} for {name}; defined: {[w.name for w in enum]}"
        ) from None


class TorchvisionVideoEncoder(nn.Module):
    """torchvision video classification model (e.g. ``r2plus1d_18``), head removed.

    Input has the same layout as for the frame encoder, ``[N, T, C, H, W]`` (``C`` 1
    or 3); gray frames are repeated to 3 channels and normalized with the
    preprocessing mean and std of the weights (Kinetics-400; the same constants
    without pretrained weights), and the model takes ``[N, 3, T, H, W]``. The output
    is one feature vector per clip, ``[N, D]``.
    """

    def __init__(self, name: str, in_channels: int, weights: str | None = None):
        super().__init__()
        import torchvision
        from torchvision.models import get_model, get_model_weights, list_models

        if name not in list_models(module=torchvision.models.video):
            raise ValueError(f"torchvision has no video model {name!r}")
        if in_channels not in (1, 3):
            raise ValueError("the video encoder accepts 1 or 3 channels")
        w = resolve_video_weights(name, weights)
        net = get_model(name, weights=w)
        for attr in _HEAD_ATTRS:
            if hasattr(net, attr):
                self.out_dim = _head_in_features(getattr(net, attr))
                setattr(net, attr, nn.Identity())
                break
        else:
            raise ValueError(f"{name}: classifier head not found")
        preprocess = (w or get_model_weights(name).DEFAULT).transforms()
        self.net, self.in_channels = net, in_channels
        self.weights_name = None if w is None else f"{type(w).__name__}.{w.name}"
        self.register_buffer("mean", torch.tensor(preprocess.mean).view(1, 1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(preprocess.std).view(1, 1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] == 1:
            x = x.expand(-1, -1, 3, -1, -1)
        x = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)
        return self.net(x.permute(0, 2, 1, 3, 4).contiguous()).flatten(1)


def fill_padding(clips: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Resample the valid frames of a padded clip to ``T`` frames, nearest neighbor.

    ``clips [N, T, ...]``, ``mask [N, T]``: the valid frames come first
    (``RwmaDataset``). Frame ``t`` is valid frame number ``⌊t·n/T⌋``: order is kept
    and padding (zero) frames do not reach the spatio-temporal encoder. A clip whose
    frames are all valid is unchanged.
    """
    n_clips, t = mask.shape
    n = mask.sum(1)
    if bool((n == 0).any()):
        raise ValueError("cannot encode a clip with no valid frame")
    steps = torch.arange(t, device=mask.device)
    if not torch.equal(mask.bool(), steps.unsqueeze(0) < n.unsqueeze(1)):
        raise ValueError("padding frames are not at the end")
    if bool((n == t).all()):
        return clips
    idx = (steps.unsqueeze(0) * n.unsqueeze(1)) // t  # [N, T], < n in every row
    return clips[torch.arange(n_clips, device=mask.device).unsqueeze(1), idx]


class MultiViewClipNet(nn.Module):
    """Video encoder -> clip features per view -> view fusion -> unit head.

    The ``[T, H, W]`` clip of each view is encoded as a whole (space and time
    together; time is reduced inside the encoder). Only the clips of present views
    are encoded; a padded clip is filled with ``fill_padding``. Fusion and head are
    as in ``MultiViewUnitNet``: view features multiplied by the presence mask are
    concatenated in a fixed view order together with the mask; Linear + ReLU +
    Dropout + Linear.
    """

    def __init__(
        self,
        views: list[str],
        num_units: int,
        num_classes: int,
        in_channels: int = 1,
        encoder: str = "r2plus1d_18",
        weights: str | None = None,
        head_hidden: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.views, self.num_units, self.num_classes = (
            list(views),
            num_units,
            num_classes,
        )
        self.encoder = TorchvisionVideoEncoder(encoder, in_channels, weights)
        fused = len(self.views) * (self.encoder.out_dim + 1)
        self.head = nn.Sequential(
            nn.Linear(fused, head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, num_units * num_classes),
        )

    def forward(
        self,
        views: dict[str, torch.Tensor],
        view_mask: torch.Tensor,
        time_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.stack([views[v] for v in self.views], dim=1)  # [B, V, T, C, H, W]
        b, v = x.shape[:2]
        present = view_mask.bool()  # [B, V]
        feats = x.new_zeros(b, v, self.encoder.out_dim, dtype=torch.float32)
        if present.any():
            clips = fill_padding(x[present], time_mask[present])  # [N, T, C, H, W]
            enc = self.encoder(clips)  # [N, D], present views only
            feats = feats.to(enc.dtype)
            feats[present] = enc
        per_view = feats * view_mask.unsqueeze(-1).to(feats.dtype)
        fused = torch.cat(
            [per_view, view_mask.unsqueeze(-1).to(per_view.dtype)], dim=-1
        )
        logits = self.head(fused.flatten(1))
        return logits.view(b, self.num_units, self.num_classes)


def _video_factory(encoder: str):
    def build(
        in_channels: int, num_classes: int, num_units: int, views: list[str], **params
    ):
        if "encoder" in params:
            raise ValueError(
                f"for model {encoder} the encoder is part of the model name; do not pass "
                "the encoder parameter"
            )
        return MultiViewClipNet(
            views=views,
            num_units=num_units,
            num_classes=num_classes,
            in_channels=in_channels,
            encoder=encoder,
            **params,
        )

    return build


MODELS.register("rwma_mv_r2plus1d")(_video_factory("r2plus1d_18"))
