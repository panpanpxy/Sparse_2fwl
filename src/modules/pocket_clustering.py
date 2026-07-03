# src/modules/pocket_clustering.py

from __future__ import annotations

import torch
from torch import Tensor


@torch.no_grad()
def probability_nms_pocket_candidates(
    pos: Tensor,
    prob: Tensor,
    batch: Tensor,
    max_centers: int = 16,
    candidate_pool_topk: int = 512,
    min_prob: float = 0.0,
    center_radius: float = 6.0,
    suppression_radius: float = 10.0,
    weight_power: float = 2.0,
    min_cluster_size: int = 1,
) -> dict[str, Tensor]:
    """
    Generate diverse coarse pocket centers from residue pocket probabilities.

    Important:
        pos must be original physical residue coordinates in Å,
        not EGNN-updated neural coordinates.

    Args:
        pos:   [N, 3]
        prob:  [N]
        batch: [N]
    Returns:
        centers:    [B, max_centers, 3]
        confidence: [B, max_centers, 1]
        mask:       [B, max_centers]
    """
    device = pos.device
    dtype = pos.dtype

    num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0

    centers_out = torch.zeros(num_graphs, max_centers, 3, device=device, dtype=dtype)
    conf_out = torch.zeros(num_graphs, max_centers, 1, device=device, dtype=dtype)
    mask_out = torch.zeros(num_graphs, max_centers, device=device, dtype=torch.bool)

    for b in range(num_graphs):
        idx_b = torch.where(batch == b)[0]
        if idx_b.numel() == 0:
            continue

        pos_b = pos[idx_b]
        prob_b = prob[idx_b].view(-1)

        n = pos_b.size(0)
        pool_k = min(candidate_pool_topk, n)

        order = torch.topk(prob_b, k=pool_k, largest=True).indices
        suppressed = torch.zeros(n, dtype=torch.bool, device=device)

        selected_centers = []
        selected_scores = []

        for seed_idx in order:
            seed_idx = seed_idx.item()

            if len(selected_centers) >= max_centers:
                break

            if suppressed[seed_idx]:
                continue

            seed_prob = prob_b[seed_idx]
            if seed_prob < min_prob:
                break

            seed_pos = pos_b[seed_idx]
            d = torch.norm(pos_b - seed_pos.view(1, 3), dim=-1)

            local_mask = d <= center_radius

            if local_mask.sum() < min_cluster_size:
                local_mask = torch.zeros_like(local_mask)
                local_mask[seed_idx] = True

            local_pos = pos_b[local_mask]
            local_prob = prob_b[local_mask].clamp_min(1e-6)

            weights = local_prob.pow(weight_power)
            center = (weights.view(-1, 1) * local_pos).sum(dim=0) / weights.sum()

            # Confidence is peak probability, kept in [0, 1].
            score = seed_prob

            selected_centers.append(center)
            selected_scores.append(score)

            # NMS suppression for diversity.
            suppressed = suppressed | (d <= suppression_radius)

        # Fallback: if no center is selected, use the highest-probability residue.
        if len(selected_centers) == 0:
            best = torch.argmax(prob_b)
            selected_centers = [pos_b[best]]
            selected_scores = [prob_b[best]]

        m = min(len(selected_centers), max_centers)
        centers_out[b, :m] = torch.stack(selected_centers[:m], dim=0)
        conf_out[b, :m, 0] = torch.stack(selected_scores[:m], dim=0)
        mask_out[b, :m] = True

    return {
        "centers": centers_out,
        "confidence": conf_out,
        "mask": mask_out,
    }