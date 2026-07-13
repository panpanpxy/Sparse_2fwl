# src/modules/binding_site_confusion.py

from __future__ import annotations

from pathlib import Path
import json

import torch
from torch import Tensor
from torchmetrics import Metric


def _safe_div(num: Tensor, den: Tensor) -> Tensor:
    return num.float() / den.float().clamp_min(1.0)


class BinaryResidueConfusion(Metric):
    """
    Residue-level binary confusion matrix.

    Rows = ground truth
    Cols = prediction

        [[TN, FP],
         [FN, TP]]
    """

    full_state_update = False

    def __init__(self, threshold: float = 0.5):
        super().__init__()
        self.threshold = threshold

        self.add_state("tn", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")
        self.add_state("fp", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")
        self.add_state("fn", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")
        self.add_state("tp", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")

    def update(self, pred_prob: Tensor, target: Tensor) -> None:
        pred = pred_prob.detach().view(-1) >= self.threshold
        y = target.detach().view(-1).bool()

        self.tp += torch.logical_and(pred, y).sum()
        self.fp += torch.logical_and(pred, ~y).sum()
        self.fn += torch.logical_and(~pred, y).sum()
        self.tn += torch.logical_and(~pred, ~y).sum()

    def compute(self) -> dict[str, Tensor]:
        precision = _safe_div(self.tp, self.tp + self.fp)
        recall = _safe_div(self.tp, self.tp + self.fn)
        specificity = _safe_div(self.tn, self.tn + self.fp)
        f1 = _safe_div(2 * precision * recall, precision + recall)

        return {
            "tn": self.tn,
            "fp": self.fp,
            "fn": self.fn,
            "tp": self.tp,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1": f1,
        }

    def matrix(self) -> Tensor:
        return torch.stack(
            [
                torch.stack([self.tn, self.fp]),
                torch.stack([self.fn, self.tp]),
            ]
        )


class CenterDetectionConfusion(Metric):
    """
    Center-level detection statistics.

    No TN is defined for 3D point-set prediction.

    We report:
        TP: predicted center matches one GT center within threshold
        FP: predicted center does not match GT
        FN: GT center not covered
    """

    full_state_update = False

    def __init__(
        self,
        threshold: float = 4.0,
        use_top_m: bool = True,
        top_n: int | None = None,
    ):
        super().__init__()
        self.threshold = threshold
        self.use_top_m = use_top_m
        self.top_n = top_n

        self.add_state("fp", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")
        self.add_state("fn", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")
        self.add_state("tp", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")

    def update(
        self,
        pred_centers: Tensor,
        pred_confidence: Tensor,
        gt_centers: Tensor,
        gt_batch: Tensor,
        pred_mask: Tensor | None = None,
    ) -> None:
        pred_centers = pred_centers.detach()

        pred_confidence = pred_confidence.detach()
        if pred_confidence.dim() == 3:
            pred_confidence = pred_confidence.squeeze(-1)

        bsz, k, _ = pred_centers.shape

        batch_tp = pred_centers.new_tensor(0, dtype=torch.long)
        batch_fp = pred_centers.new_tensor(0, dtype=torch.long)
        batch_fn = pred_centers.new_tensor(0, dtype=torch.long)

        for b in range(bsz):
            gt_b = gt_centers[gt_batch == b].detach()
            num_gt = gt_b.size(0)

            if num_gt == 0:
                continue

            if pred_mask is None:
                valid = torch.ones(k, dtype=torch.bool, device=pred_centers.device)
            else:
                valid = pred_mask[b].bool()

            pred_b_all = pred_centers[b][valid]
            conf_b_all = pred_confidence[b][valid]

            if pred_b_all.numel() == 0:
                batch_fn += num_gt
                continue

            order = torch.argsort(conf_b_all, descending=True)

            if self.use_top_m:
                keep = min(num_gt, pred_b_all.size(0))
                order = order[:keep]
            elif self.top_n is not None:
                keep = min(self.top_n, pred_b_all.size(0))
                order = order[:keep]

            pred_b = pred_b_all[order]

            matched_gt = torch.zeros(num_gt, dtype=torch.bool, device=pred_centers.device)

            for p in pred_b:
                d = torch.norm(gt_b - p.view(1, 3), dim=-1)
                d = d.masked_fill(matched_gt, float("inf"))

                min_dist, min_idx = torch.min(d, dim=0)

                if min_dist <= self.threshold:
                    batch_tp += 1
                    matched_gt[min_idx] = True
                else:
                    batch_fp += 1

            batch_fn += (~matched_gt).sum()

        self.tp += batch_tp
        self.fp += batch_fp
        self.fn += batch_fn

    def compute(self) -> dict[str, Tensor]:
        precision = _safe_div(self.tp, self.tp + self.fp)
        recall = _safe_div(self.tp, self.tp + self.fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)

        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def pseudo_matrix(self) -> Tensor:
        zero = torch.zeros_like(self.tp)
        return torch.stack(
            [
                torch.stack([zero, self.fp]),
                torch.stack([self.fn, self.tp]),
            ]
        )


class ProposalCoverageRecall(Metric):
    """Recall of GT centers covered by at least one top-K proposal.

    Each GT center is checked independently. A proposal may therefore cover
    multiple GT centers; no one-to-one matching or false-positive count is
    used for this crop-coverage metric.
    """

    full_state_update = False

    def __init__(self, threshold: float, top_n: int):
        super().__init__()

        if threshold <= 0:
            raise ValueError(f"threshold must be positive, got {threshold}")
        if top_n <= 0:
            raise ValueError(f"top_n must be positive, got {top_n}")

        self.threshold = float(threshold)
        self.top_n = int(top_n)

        self.add_state(
            "covered_gt",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "missed_gt",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "total_gt",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    def update(
        self,
        pred_centers: Tensor,
        pred_confidence: Tensor,
        gt_centers: Tensor,
        gt_batch: Tensor,
        pred_mask: Tensor | None = None,
    ) -> None:
        pred_centers = pred_centers.detach()
        pred_confidence = pred_confidence.detach()
        gt_centers = gt_centers.detach()
        gt_batch = gt_batch.detach().view(-1)

        if pred_centers.ndim != 3 or pred_centers.size(-1) != 3:
            raise ValueError(
                "pred_centers must have shape [B, K, 3], "
                f"got {tuple(pred_centers.shape)}"
            )

        if pred_confidence.ndim == 3:
            if pred_confidence.size(-1) != 1:
                raise ValueError(
                    "pred_confidence must have shape [B, K] or [B, K, 1], "
                    f"got {tuple(pred_confidence.shape)}"
                )
            pred_confidence = pred_confidence.squeeze(-1)

        batch_size, num_candidates, _ = pred_centers.shape
        expected_shape = (batch_size, num_candidates)
        if pred_confidence.shape != expected_shape:
            raise ValueError(
                "pred_confidence shape does not match pred_centers: "
                f"got {tuple(pred_confidence.shape)}, expected {expected_shape}"
            )
        if gt_centers.ndim != 2 or gt_centers.size(-1) != 3:
            raise ValueError(
                "gt_centers must have shape [M, 3], "
                f"got {tuple(gt_centers.shape)}"
            )
        if gt_batch.numel() != gt_centers.size(0):
            raise ValueError("gt_batch and gt_centers must have the same length")

        if pred_mask is not None:
            pred_mask = pred_mask.detach().bool()
            if pred_mask.shape != expected_shape:
                raise ValueError(
                    f"pred_mask must have shape {expected_shape}, "
                    f"got {tuple(pred_mask.shape)}"
                )

        batch_covered = pred_centers.new_zeros((), dtype=torch.long)
        batch_missed = pred_centers.new_zeros((), dtype=torch.long)
        batch_total = pred_centers.new_zeros((), dtype=torch.long)

        for batch_idx in range(batch_size):
            gt_b = gt_centers[gt_batch == batch_idx]
            num_gt = gt_b.size(0)
            if num_gt == 0:
                continue

            batch_total += num_gt
            valid = (
                pred_mask[batch_idx]
                if pred_mask is not None
                else torch.ones(
                    num_candidates,
                    dtype=torch.bool,
                    device=pred_centers.device,
                )
            )
            pred_b = pred_centers[batch_idx][valid]
            conf_b = pred_confidence[batch_idx][valid]

            if pred_b.size(0) == 0:
                batch_missed += num_gt
                continue

            keep = min(self.top_n, pred_b.size(0))
            order = torch.argsort(conf_b, descending=True)[:keep]
            top_centers = pred_b[order]

            distances = torch.cdist(
                gt_b.to(dtype=top_centers.dtype),
                top_centers,
                p=2,
            )
            covered = distances.min(dim=1).values <= self.threshold
            batch_covered += covered.sum()
            batch_missed += (~covered).sum()

        self.covered_gt += batch_covered
        self.missed_gt += batch_missed
        self.total_gt += batch_total

    def compute(self) -> dict[str, Tensor]:
        return {
            "covered_gt": self.covered_gt,
            "missed_gt": self.missed_gt,
            "total_gt": self.total_gt,
            "recall": _safe_div(self.covered_gt, self.total_gt),
        }


def save_confusion_json(
    path: str | Path,
    residue_result: dict[str, Tensor],
    topm_center_result: dict[str, Tensor],
    topk_center_result: dict[str, Tensor],
    top8_center_result: dict[str, Tensor] | None = None,
    top4_center_result: dict[str, Tensor] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "residue_level": {
            k: float(v.detach().cpu()) for k, v in residue_result.items()
        },
        "center_level_topm": {
            k: float(v.detach().cpu()) for k, v in topm_center_result.items()
        },
        "center_level_allk": {
            k: float(v.detach().cpu()) for k, v in topk_center_result.items()
        },
        "note": "Center-level TN is undefined for 3D point-set prediction.",
    }
    if top8_center_result is not None:
        payload["center_level_top8"] = {
            k: float(v.detach().cpu()) for k, v in top8_center_result.items()
        }
    if top4_center_result is not None:
        payload["center_level_top4"] = {
            k: float(v.detach().cpu()) for k, v in top4_center_result.items()
        }

    with path.open("w") as f:
        json.dump(payload, f, indent=2)
