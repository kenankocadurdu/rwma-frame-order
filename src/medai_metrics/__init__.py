"""medai_metrics: agreement metrics used by ``rwma`` (reduced copy)."""

from __future__ import annotations

from medai_metrics.agreement import cohen_kappa_score_safe, weighted_cohen_kappa

__version__ = "0.1.0"

__all__ = ["cohen_kappa_score_safe", "weighted_cohen_kappa"]
