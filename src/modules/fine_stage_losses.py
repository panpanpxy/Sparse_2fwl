from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def merge_local_segmentation_by_max(
    local_logits: Tensor,
    local_to_global_residue: Tensor,
    num_global_residues: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Max-pool local residue logits back to global residue indices."""
    local_logits = local_logits.view(-1)
    local_to_global_residue = local_to_global_residue.view(-1).long()
    if local_logits.numel() != local_to_global_residue.numel():
        raise ValueError("local_logits and local_to_global_residue disagree on length")

    global_logits = local_logits.new_full((num_global_residues,), -torch.inf)
    covered_mask = torch.zeros(
        num_global_residues,
        device=local_logits.device,
        dtype=torch.bool,
    )
    if local_logits.numel() == 0:
        return global_logits, torch.sigmoid(global_logits), covered_mask

    global_logits.scatter_reduce_(
        0,
        local_to_global_residue,
        local_logits,
        reduce="amax",
        include_self=True,
    )
    covered_mask.index_fill_(0, local_to_global_residue, True)
    return global_logits, torch.sigmoid(global_logits), covered_mask


def dice_bce_loss_from_logits(
    logits: Tensor,
    prob: Tensor,
    target: Tensor,
    smooth: float = 1.0,
) -> Tensor:
    """Dice + BCE-with-logits loss for max-pooled segmentation predictions."""
    logits = logits.view(-1)
    prob = prob.view(-1)
    target = target.float().view(-1)
    if prob.numel() == 0:
        raise RuntimeError("Fine segmentation loss received no covered residues.")

    intersection = (prob * target).sum()
    dice = 1.0 - (2.0 * intersection + smooth) / (
        prob.sum() + target.sum() + smooth
    )
    bce = F.binary_cross_entropy_with_logits(logits, target)
    return dice + bce


def fine_segmentation_loss(
    local_logits: Tensor,
    local_to_global_residue: Tensor,
    global_labels: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Merge duplicated crop predictions and compute Dice+BCE on covered residues."""
    merged_logits, merged_prob, covered_mask = merge_local_segmentation_by_max(
        local_logits=local_logits,
        local_to_global_residue=local_to_global_residue,
        num_global_residues=global_labels.numel(),
    )
    loss = dice_bce_loss_from_logits(
        merged_logits[covered_mask],
        merged_prob[covered_mask],
        global_labels.float()[covered_mask],
    )
    return loss, merged_prob, covered_mask


def _huber_on_distance(distance: Tensor, delta: float) -> Tensor:
    target = torch.zeros_like(distance)
    return F.huber_loss(distance, target, delta=delta, reduction="none")


def fine_center_distance_loss(
    pred_centers: Tensor,
    pred_batch: Tensor,
    gt_centers: Tensor,
    gt_batch: Tensor,
    delta: float = 1.0,
) -> Tensor:
    """GT-to-nearest-pred Huber distance, evaluated independently per protein."""
    pred_batch = pred_batch.view(-1).long()
    gt_batch = gt_batch.view(-1).long()
    losses = []

    for protein_idx in gt_batch.unique(sorted=True):
        pred_idx = torch.where(pred_batch == protein_idx)[0]
        gt_idx = torch.where(gt_batch == protein_idx)[0]
        if pred_idx.numel() == 0:
            raise RuntimeError(
                "Fine center-distance loss has no predicted centers for "
                f"protein batch index {int(protein_idx.item())}."
            )
        dists = torch.cdist(gt_centers[gt_idx], pred_centers[pred_idx])
        nearest_dist = dists.min(dim=1).values
        losses.append(_huber_on_distance(nearest_dist, delta=delta))

    if not losses:
        return pred_centers.sum() * 0.0
    return torch.cat(losses, dim=0).mean()


def fine_confidence_loss(
    pred_centers: Tensor,
    conf_logits: Tensor,
    pred_batch: Tensor,
    gt_centers: Tensor,
    gt_batch: Tensor,
    gamma: float = 4.0,
    c0: float = 0.001,
) -> tuple[Tensor, Tensor]:
    """VN-EGNN-style confidence MSE for fine predicted centers."""
    pred_batch = pred_batch.view(-1).long()
    gt_batch = gt_batch.view(-1).long()
    min_dists = pred_centers.new_empty(pred_centers.size(0))

    for protein_idx in pred_batch.unique(sorted=True):
        pred_idx = torch.where(pred_batch == protein_idx)[0]
        gt_idx = torch.where(gt_batch == protein_idx)[0]
        if gt_idx.numel() == 0:
            raise RuntimeError(
                "Fine confidence loss has no GT centers for protein batch index "
                f"{int(protein_idx.item())}."
            )
        dists = torch.cdist(pred_centers[pred_idx], gt_centers[gt_idx])
        min_dists[pred_idx] = dists.min(dim=1).values

    d = min_dists.detach()
    target = torch.where(
        d <= gamma,
        1.0 - d / (2.0 * gamma),
        torch.full_like(d, float(c0)),
    )
    conf_prob = torch.sigmoid(conf_logits.view(-1))
    loss = F.mse_loss(conf_prob, target)
    return loss, target


def pred_to_gt_min_dist_mean(
    pred_centers: Tensor,
    pred_batch: Tensor,
    gt_centers: Tensor,
    gt_batch: Tensor,
) -> Tensor:
    pred_batch = pred_batch.view(-1).long()
    gt_batch = gt_batch.view(-1).long()
    min_dists = []
    for protein_idx in pred_batch.unique(sorted=True):
        pred_idx = torch.where(pred_batch == protein_idx)[0]
        gt_idx = torch.where(gt_batch == protein_idx)[0]
        if gt_idx.numel() == 0:
            continue
        min_dists.append(
            torch.cdist(pred_centers[pred_idx], gt_centers[gt_idx])
            .min(dim=1)
            .values
        )
    if not min_dists:
        return pred_centers.sum() * 0.0
    return torch.cat(min_dists, dim=0).mean()


def pred_to_gt_min_distance_per_prediction(
    pred_centers: Tensor,
    pred_batch: Tensor,
    gt_centers: Tensor,
    gt_batch: Tensor,
) -> Tensor:
    """Nearest GT-center distance for each predicted center."""
    pred_batch = pred_batch.view(-1).long()
    gt_batch = gt_batch.view(-1).long()
    min_dists = pred_centers.new_empty(pred_centers.size(0))

    for protein_idx in pred_batch.unique(sorted=True):
        pred_idx = torch.where(pred_batch == protein_idx)[0]
        gt_idx = torch.where(gt_batch == protein_idx)[0]
        if gt_idx.numel() == 0:
            raise RuntimeError(
                "Prediction-to-GT distance has no GT centers for protein batch "
                f"index {int(protein_idx.item())}."
            )
        dists = torch.cdist(pred_centers[pred_idx], gt_centers[gt_idx])
        min_dists[pred_idx] = dists.min(dim=1).values
    return min_dists


def coarse_stage_loss_from_outputs(
    seg_logits: Tensor,
    coarse_centers: Tensor,
    coarse_conf_logits: Tensor,
    coarse_batch: Tensor,
    batch,
    gamma: float = 4.0,
    c0: float = 0.001,
    huber_delta: float = 1.0,
) -> dict[str, Tensor]:
    """Stage-1-style coarse losses computed from already-produced outputs."""
    seg_logits = seg_logits.view(-1)
    coarse_centers = coarse_centers.view(-1, 3)
    coarse_conf_logits = coarse_conf_logits.view(-1)
    coarse_batch = coarse_batch.view(-1).long()

    y = batch["atom"].y.float().view(-1)
    seg_loss = dice_bce_loss_from_logits(
        logits=seg_logits,
        prob=torch.sigmoid(seg_logits),
        target=y,
    )

    gt_centers = batch["atom"].bindingsite_center
    gt_batch = batch["atom"]["bindingsite_center_batch"].view(-1).long()

    center_losses = []
    pred_min_dists = coarse_centers.new_empty(coarse_centers.size(0))
    pred_min_dists_filled = torch.zeros(
        coarse_centers.size(0),
        device=coarse_centers.device,
        dtype=torch.bool,
    )

    for protein_idx in gt_batch.unique(sorted=True):
        pred_idx = torch.where(coarse_batch == protein_idx)[0]
        gt_idx = torch.where(gt_batch == protein_idx)[0]
        if pred_idx.numel() == 0:
            raise RuntimeError(
                "Coarse center-distance loss has no predictions for protein batch "
                f"index {int(protein_idx.item())}."
            )
        dists = torch.cdist(gt_centers[gt_idx], coarse_centers[pred_idx])
        nearest_pred_local = dists.argmin(dim=1)
        matched_pred = coarse_centers[pred_idx][nearest_pred_local]
        center_losses.append(
            _huber_on_distance(
                torch.norm(matched_pred - gt_centers[gt_idx], dim=-1),
                delta=huber_delta,
            )
        )
        pred_min_dists[pred_idx] = dists.min(dim=0).values
        pred_min_dists_filled[pred_idx] = True

    if center_losses:
        dist_loss = torch.cat(center_losses, dim=0).mean()
    else:
        dist_loss = coarse_centers.sum() * 0.0

    if not torch.all(pred_min_dists_filled):
        pred_min_dists[~pred_min_dists_filled] = float(gamma) + 1.0
    conf_target = torch.where(
        pred_min_dists.detach() <= gamma,
        1.0 - pred_min_dists.detach() / (2.0 * gamma),
        torch.full_like(pred_min_dists, float(c0)),
    )
    conf_loss = F.mse_loss(torch.sigmoid(coarse_conf_logits), conf_target)

    return {
        "seg_loss_c": seg_loss,
        "dist_loss_c": dist_loss,
        "conf_loss_c": conf_loss,
        "coarse_pred_to_gt_min_dist_mean": pred_min_dists.detach().mean(),
        "coarse_conf_target_mean": conf_target.detach().mean(),
    }


def fine_to_coarse_ranking_loss(
    refined_centers: Tensor,
    selected_coarse_conf_logits: Tensor,
    pred_batch: Tensor,
    gt_centers: Tensor,
    gt_batch: Tensor,
    tau: float = 4.0,
    mode: str = "exp",
    threshold: float = 4.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Calibrate selected coarse confidence against detached fine-stage quality."""
    fine_dist = pred_to_gt_min_distance_per_prediction(
        pred_centers=refined_centers,
        pred_batch=pred_batch,
        gt_centers=gt_centers,
        gt_batch=gt_batch,
    )
    if mode == "exp":
        target = torch.exp(-fine_dist / max(float(tau), 1e-8))
    elif mode == "binary":
        target = (fine_dist < float(threshold)).to(refined_centers.dtype)
    else:
        raise ValueError(f"Unsupported rank target mode: {mode!r}")

    target = target.detach()
    loss = F.mse_loss(torch.sigmoid(selected_coarse_conf_logits.view(-1)), target)
    return loss, target, fine_dist
