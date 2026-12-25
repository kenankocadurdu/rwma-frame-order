"""The training loop: epochs, AMP, validation, checkpointing, early stopping.

The loop is task-agnostic: batch layout, forward pass, loss and validation
metrics come from the :class:`~medai.tasks.Task`.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from medai.train.tracking import Tracker

if TYPE_CHECKING:
    from medai.tasks.base import Task

__all__ = ["CHECKPOINT_DIR", "Trainer", "TrainResult", "epoch_checkpoint_name"]

logger = logging.getLogger("medai.train")

#: Directory (inside the run directory) of the kept epoch checkpoints.
CHECKPOINT_DIR = "checkpoints"


def epoch_checkpoint_name(epoch: int) -> str:
    """Name of an epoch checkpoint (``epoch_005``; the file adds ``.pt``)."""
    return f"epoch_{epoch:03d}"


@dataclass
class TrainResult:
    """Outcome of a training run."""

    best_metric: float | None  # None: the monitor was never finite
    best_epoch: int
    history: list[dict[str, float]] = field(default_factory=list)
    # "monitor": best.pt is the epoch with the best monitor value; "last_epoch":
    # no finite validation value, so best.pt is the last epoch
    best_selection: str = "monitor"


def _build_optimizer(name: str, params, lr: float, weight_decay: float):
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer {name!r}.")


class Trainer:
    """Drives optimisation of one model on one train/val split."""

    def __init__(
        self,
        model: nn.Module,
        task: Task,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        amp: bool = True,
        monitor: str = "val_dice",
        monitor_mode: str = "max",
        grad_accum_steps: int = 1,
    ) -> None:
        if monitor_mode not in ("max", "min"):
            raise ValueError(f"monitor_mode must be 'max' or 'min', got {monitor_mode}")
        if grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1.")
        self.model = model.to(device)
        self.task = task
        # Losses may hold tensors (e.g. class weights) that must share the device.
        self.loss_fn = loss_fn.to(device) if isinstance(loss_fn, nn.Module) else loss_fn
        self.optimizer = optimizer
        self.device = device
        self.monitor = monitor
        self.monitor_mode = monitor_mode
        self.grad_accum_steps = grad_accum_steps
        self.use_amp = amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.use_amp)

    def _train_epoch(self, loader, epoch: int = 0, epochs: int = 0) -> dict[str, float]:
        """One pass over ``loader``; returns mean loss and the skipped-batch count
        (batches whose targets were entirely masked contribute no gradient).

        Every optimiser step applies the mean gradient of its group of
        ``grad_accum_steps`` batches; skipped batches do not count towards a group.
        A shorter last group is scaled to the mean of its own batches (G-11).
        """
        self.model.train()
        total, n, skipped, pending = 0.0, 0, 0, 0
        self.optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(loader, desc=f"epoch {epoch}/{epochs} train", leave=False)
        for batch in pbar:
            inputs, targets, n_batch = self.task.prepare_batch(batch, self.device)
            with torch.autocast(self.device.type, enabled=self.use_amp):
                outputs = self.task.forward(self.model, inputs)
                loss = self.task.compute_loss(self.loss_fn, outputs, targets)
            if loss is None:
                skipped += 1
                continue
            self.scaler.scale(loss / self.grad_accum_steps).backward()
            pending += 1
            if pending == self.grad_accum_steps:
                self._step()
                pending = 0
            total += float(loss.item()) * n_batch
            n += n_batch
            pbar.set_postfix(loss=f"{total / max(n, 1):.4f}")
        if pending:
            # each batch was divided by grad_accum_steps, but only `pending` came
            factor = self.grad_accum_steps / pending
            for group in self.optimizer.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        p.grad.mul_(factor)
            self._step()
        return {"train_loss": total / max(n, 1), "skipped_batches": skipped}

    def _step(self) -> None:
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)

    def validate(self, loader) -> dict[str, float]:
        metrics = self.task.validate(self.model, loader, self.device)
        if self.monitor not in metrics:
            raise KeyError(
                f"monitor {self.monitor!r} is not produced by task "
                f"{type(self.task).__name__}; available: {sorted(metrics)}"
            )
        return metrics

    def _is_better(self, current: float, best: float) -> bool:
        if not math.isfinite(current):
            return False
        if self.monitor_mode == "max":
            return current > best
        return current < best

    def _log_epoch(
        self,
        epoch: int,
        epochs: int,
        row: dict[str, float],
        best: float,
        improved: bool,
        since_improved: int,
        patience: int | None,
    ) -> None:
        """Emit a one-line per-epoch summary to console + file (via logging)."""
        parts = [f"epoch {epoch:>3}/{epochs}", f"train_loss {row['train_loss']:.4f}"]
        if row.get("skipped_batches"):
            parts.append(f"skipped {int(row['skipped_batches'])}")
        val_keys = [k for k in row if k.startswith("val_")]
        if val_keys:
            parts += [f"{k} {row[k]:.4f}" for k in val_keys]
            parts.append(f"best {best:.4f}")
            if improved:
                parts.append("✓ saved best.pt")
            elif patience is not None:
                parts.append(f"no-improve {since_improved}/{patience}")
        parts.append(f"{row['epoch_time_s']:.1f}s")
        logger.info(" | ".join(parts))

    def fit(
        self,
        train_loader,
        val_loader,
        epochs: int,
        run_dir: Path,
        early_stopping_patience: int | None,
        val_interval: int,
        tracker: Tracker,
        checkpoint_epochs: Collection[int] = (),
    ) -> TrainResult:
        """``checkpoint_epochs``: the weights at the end of these epochs are also kept
        as ``checkpoints/epoch_NNN.pt`` (after the epoch's validation, i.e. the same
        weights as ``last.pt`` at that point). Epochs after an early stop are not
        reached and have no checkpoint."""
        best = -np.inf if self.monitor_mode == "max" else np.inf
        best_epoch = -1
        history: list[dict[str, float]] = []
        since_improved = 0
        cuda = self.device.type == "cuda"
        keep = set(checkpoint_epochs)
        if keep:
            (run_dir / CHECKPOINT_DIR).mkdir(exist_ok=True)

        for epoch in range(1, epochs + 1):
            if cuda:
                torch.cuda.reset_peak_memory_stats(self.device)
            start = time.perf_counter()
            row: dict[str, float] = {"epoch": epoch}
            row.update(self._train_epoch(train_loader, epoch, epochs))

            improved = False
            if val_loader is not None and epoch % val_interval == 0:
                row.update(self.validate(val_loader))
                current = float(row[self.monitor])
                if self._is_better(current, best):
                    best, best_epoch, since_improved = current, epoch, 0
                    improved = True
                    torch.save(self.model.state_dict(), run_dir / "best.pt")
                else:
                    since_improved += 1

            row["epoch_time_s"] = time.perf_counter() - start
            if cuda:
                row["peak_mem_mb"] = (
                    torch.cuda.max_memory_allocated(self.device) / 2**20
                )
            tracker.log_metrics(row, step=epoch)
            history.append(row)
            torch.save(self.model.state_dict(), run_dir / "last.pt")
            if epoch in keep:
                name = f"{epoch_checkpoint_name(epoch)}.pt"
                torch.save(self.model.state_dict(), run_dir / CHECKPOINT_DIR / name)
            self._log_epoch(
                epoch,
                epochs,
                row,
                best,
                improved,
                since_improved,
                early_stopping_patience,
            )

            if (
                early_stopping_patience is not None
                and since_improved >= early_stopping_patience
            ):
                logger.info(
                    "Early stopping at epoch %d: no %s improvement for %d "
                    "epochs. Best %s %.4f @ epoch %d.",
                    epoch,
                    self.monitor,
                    early_stopping_patience,
                    self.monitor,
                    best,
                    best_epoch,
                )
                break

        if best_epoch == -1:  # no (finite) validation: best == last
            if val_loader is not None:
                logger.warning(
                    "%s was never finite; best.pt is the last epoch.", self.monitor
                )
            torch.save(self.model.state_dict(), run_dir / "best.pt")
            # no value to report: 0.0 would read as a real score (external review)
            return TrainResult(
                best_metric=None,
                best_epoch=len(history),
                history=history,
                best_selection="last_epoch",
            )
        return TrainResult(
            best_metric=float(best), best_epoch=best_epoch, history=history
        )
