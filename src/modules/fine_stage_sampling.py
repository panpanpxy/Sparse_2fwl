from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


def select_topk_coarse_candidates(
    coarse_centers: Tensor,
    coarse_confidence: Tensor,
    coarse_batch: Tensor,
    top_k: int,
) -> dict[str, Tensor]:
    """Select the top-K coarse candidates per protein by coarse confidence."""
    if coarse_centers.ndim != 2 or coarse_centers.size(-1) != 3:
        raise ValueError(
            f"coarse_centers must have shape [K_total, 3], got {coarse_centers.shape}"
        )
    confidence = coarse_confidence.view(-1)
    coarse_batch = coarse_batch.view(-1).long()
    if coarse_centers.size(0) != confidence.numel():
        raise ValueError("coarse_centers and coarse_confidence disagree on K_total")
    if coarse_centers.size(0) != coarse_batch.numel():
        raise ValueError("coarse_centers and coarse_batch disagree on K_total")

    centers_out = []
    confidence_out = []
    batch_out = []
    indices_out = []

    confidence_prob = torch.sigmoid(confidence)
    for protein_idx in coarse_batch.unique(sorted=True):
        candidate_idx = torch.where(coarse_batch == protein_idx)[0]
        if candidate_idx.numel() == 0:
            raise RuntimeError(
                "Stage-2 fine training has no coarse candidates for protein "
                f"batch index {int(protein_idx.item())}."
            )
        available = min(top_k, int(candidate_idx.numel()))
        order = torch.topk(
            confidence_prob[candidate_idx],
            k=available,
            largest=True,
        ).indices
        selected = candidate_idx[order]
        if available < top_k:
            repeat_count = top_k - available
            selected = torch.cat(
                [
                    selected,
                    selected[:1].expand(repeat_count),
                ],
                dim=0,
            )
        centers_out.append(coarse_centers[selected])
        confidence_out.append(confidence[selected])
        batch_out.append(coarse_batch[selected])
        indices_out.append(selected)

    if not centers_out:
        raise RuntimeError("No coarse candidates were available for Stage-2 top-K.")

    return {
        "centers": torch.cat(centers_out, dim=0),
        "confidence": torch.cat(confidence_out, dim=0),
        "batch": torch.cat(batch_out, dim=0),
        "indices": torch.cat(indices_out, dim=0),
    }


def teacher_forcing_probability(
    current_epoch: int,
    total_stage2_epochs: int,
    p_max: float = 0.75,
    p_min: float = 0.25,
) -> float:
    progress = current_epoch / max(total_stage2_epochs, 1)
    p_tf = p_min + (p_max - p_min) * (1.0 - progress)
    return float(min(p_max, max(p_min, p_tf)))


def scheduled_sample_initial_centers(
    coarse_centers: Tensor,
    coarse_batch: Tensor,
    gt_centers: Tensor,
    gt_center_batch: Tensor,
    p_tf: float,
    sigma: float,
    training: bool,
) -> dict[str, Tensor]:
    """Sample z0 exactly from GT-nearest scheduled sampling or coarse centers."""
    if coarse_centers.ndim != 2 or coarse_centers.size(-1) != 3:
        raise ValueError(
            f"coarse_centers must have shape [K_total, 3], got {coarse_centers.shape}"
        )
    coarse_centers = coarse_centers.detach()
    coarse_batch = coarse_batch.view(-1).long()
    gt_center_batch = gt_center_batch.view(-1).long()
    if coarse_centers.size(0) != coarse_batch.numel():
        raise ValueError("coarse_centers and coarse_batch disagree on K_total")

    matched_gt = torch.empty_like(coarse_centers)
    matched_idx = torch.empty(
        coarse_centers.size(0), device=coarse_centers.device, dtype=torch.long
    )
    nearest_dist = torch.empty(
        coarse_centers.size(0), device=coarse_centers.device, dtype=coarse_centers.dtype
    )

    for protein_idx in coarse_batch.unique(sorted=True):
        pred_idx = torch.where(coarse_batch == protein_idx)[0]
        gt_idx = torch.where(gt_center_batch == protein_idx)[0]
        if gt_idx.numel() == 0:
            raise RuntimeError(
                "Scheduled sampling requires at least one GT binding-site center "
                f"for protein batch index {int(protein_idx.item())}."
            )

        dists = torch.cdist(coarse_centers[pred_idx], gt_centers[gt_idx])
        nearest_local = dists.argmin(dim=1)
        matched_global = gt_idx[nearest_local]
        matched_idx[pred_idx] = matched_global
        matched_gt[pred_idx] = gt_centers[matched_global]
        nearest_dist[pred_idx] = dists[
            torch.arange(pred_idx.numel(), device=coarse_centers.device),
            nearest_local,
        ]

    effective_p_tf = float(p_tf) if training else 0.0
    effective_p_tf = min(1.0, max(0.0, effective_p_tf))
    use_teacher = (
        torch.rand(coarse_centers.size(0), device=coarse_centers.device)
        < effective_p_tf
    )
    if not training:
        use_teacher.zero_()

    noise = torch.randn_like(coarse_centers) * float(sigma)
    teacher_centers = matched_gt + noise
    z0 = torch.where(use_teacher.unsqueeze(-1), teacher_centers, coarse_centers)

    return {
        "z0": z0.detach(),
        "matched_gt_centers": matched_gt,
        "matched_gt_index": matched_idx,
        "use_teacher": use_teacher,
        "nearest_gt_dist": nearest_dist,
    }


def _protein_name(batch: Any, protein_idx: int) -> str:
    names = getattr(batch, "protein_name", None)
    if names is None:
        try:
            names = batch["protein_name"]
        except Exception:
            names = None
    if isinstance(names, (list, tuple)) and protein_idx < len(names):
        return str(names[protein_idx])
    if isinstance(names, str) and protein_idx == 0:
        return names
    return f"batch_index={protein_idx}"


def build_fine_stage_batch(
    batch: Any,
    z0: Tensor,
    candidate_batch: Tensor,
    coarse_confidence: Tensor,
    coarse_seg_logits: Tensor | None,
    crop_radius: float = 20.0,
    include_coarse_seg_prob: bool = True,
) -> dict[str, Tensor]:
    """Construct one local residue crop and one virtual node per candidate."""
    z0 = z0.detach()
    candidate_batch = candidate_batch.detach().view(-1).long()
    coarse_confidence = coarse_confidence.detach().view(-1)
    if z0.ndim != 2 or z0.size(-1) != 3:
        raise ValueError(f"z0 must have shape [K_total, 3], got {z0.shape}")
    if z0.size(0) != candidate_batch.numel():
        raise ValueError("z0 and candidate_batch disagree on K_total")
    if z0.size(0) != coarse_confidence.numel():
        raise ValueError("z0 and coarse_confidence disagree on K_total")

    x_atom = batch.x_dict["atom"]
    pos_atom = batch.pos_dict["atom"]
    y_atom = batch["atom"].y
    atom_batch = batch["atom"].batch.long()
    edge_rr_global = batch.edge_index_dict[("atom", "to", "atom")]
    num_global_residues = x_atom.size(0)

    if include_coarse_seg_prob:
        if coarse_seg_logits is None:
            raise ValueError(
                "coarse_seg_logits is required when include_coarse_seg_prob=True"
            )
        coarse_seg_prob = torch.sigmoid(coarse_seg_logits.detach().view(-1))
        if coarse_seg_prob.numel() != num_global_residues:
            raise ValueError(
                "coarse_seg_logits must have one value per global residue: "
                f"got {coarse_seg_prob.numel()} for {num_global_residues}"
            )
    else:
        coarse_seg_prob = None

    local_x_parts = []
    local_pos_parts = []
    local_y_parts = []
    local_to_global_parts = []
    residue_to_virtual_parts = []
    edge_rr_parts = []
    edge_rv_parts = []

    local_offset = 0
    edge_src_global = edge_rr_global[0]
    edge_dst_global = edge_rr_global[1]

    with torch.no_grad():
        for virtual_idx in range(z0.size(0)):
            protein_idx = int(candidate_batch[virtual_idx].item())
            residue_idx = torch.where(atom_batch == protein_idx)[0]
            distances = torch.norm(pos_atom[residue_idx] - z0[virtual_idx], dim=-1)
            selected_global = residue_idx[distances <= float(crop_radius)]
            if selected_global.numel() == 0:
                protein_name = _protein_name(batch, protein_idx)
                raise RuntimeError(
                    "Fine-stage crop has zero residues for "
                    f"{protein_name}, candidate {virtual_idx}, "
                    f"crop_radius={crop_radius}."
                )

            x_selected = x_atom[selected_global]
            if include_coarse_seg_prob:
                x_selected = torch.cat(
                    [x_selected, coarse_seg_prob[selected_global].unsqueeze(-1)],
                    dim=-1,
                )

            local_x_parts.append(x_selected)
            local_pos_parts.append(pos_atom[selected_global])
            local_y_parts.append(y_atom[selected_global])
            local_to_global_parts.append(selected_global)

            local_idx = torch.arange(
                local_offset,
                local_offset + selected_global.numel(),
                device=z0.device,
                dtype=torch.long,
            )
            residue_to_virtual_parts.append(
                torch.full_like(local_idx, virtual_idx, dtype=torch.long)
            )
            edge_rv_parts.append(
                torch.stack(
                    [
                        local_idx,
                        torch.full_like(local_idx, virtual_idx, dtype=torch.long),
                    ],
                    dim=0,
                )
            )

            global_to_local = torch.full(
                (num_global_residues,),
                -1,
                device=z0.device,
                dtype=torch.long,
            )
            global_to_local[selected_global] = local_idx
            edge_mask = (
                (global_to_local[edge_src_global] >= 0)
                & (global_to_local[edge_dst_global] >= 0)
            )
            if edge_mask.any():
                edge_rr_parts.append(
                    torch.stack(
                        [
                            global_to_local[edge_src_global[edge_mask]],
                            global_to_local[edge_dst_global[edge_mask]],
                        ],
                        dim=0,
                    )
                )
            local_offset += selected_global.numel()

    x_residue_f = torch.cat(local_x_parts, dim=0)
    pos_residue_f = torch.cat(local_pos_parts, dim=0)
    y_residue_f = torch.cat(local_y_parts, dim=0)
    local_to_global_residue = torch.cat(local_to_global_parts, dim=0)
    residue_to_virtual = torch.cat(residue_to_virtual_parts, dim=0)
    edge_index_residue_virtual = torch.cat(edge_rv_parts, dim=1)
    if edge_rr_parts:
        edge_index_residue_residue = torch.cat(edge_rr_parts, dim=1)
    else:
        edge_index_residue_residue = torch.empty(
            2, 0, device=z0.device, dtype=torch.long
        )
    edge_index_virtual_residue = edge_index_residue_virtual.flip(0)

    x_virtual = x_residue_f.new_zeros((z0.size(0), x_residue_f.size(-1)))
    x_virtual[:, -1] = torch.sigmoid(coarse_confidence).to(x_virtual.dtype)

    if edge_index_residue_virtual.size(0) != 2:
        raise RuntimeError("edge_index_residue_virtual must have shape [2, E].")
    if edge_index_residue_virtual.size(1) != x_residue_f.size(0):
        raise RuntimeError(
            "Every local residue must connect to exactly one virtual node."
        )
    if int(edge_index_residue_virtual[1].max().item()) >= z0.size(0):
        raise RuntimeError("Residue-virtual edge references an invalid virtual node.")
    counts = torch.bincount(edge_index_residue_virtual[1], minlength=z0.size(0))
    if not torch.all(counts > 0):
        raise RuntimeError(
            "Every fine-stage virtual node must have at least one residue."
        )

    return {
        "x_residue": x_residue_f,
        "pos_residue": pos_residue_f,
        "x_virtual": x_virtual,
        "pos_virtual": z0,
        "edge_index_residue_residue": edge_index_residue_residue,
        "edge_index_residue_virtual": edge_index_residue_virtual,
        "edge_index_virtual_residue": edge_index_virtual_residue,
        "local_to_global_residue": local_to_global_residue,
        "virtual_to_protein_batch": candidate_batch,
        "residue_to_virtual": residue_to_virtual,
        "residue_labels": y_residue_f,
        "gt_centers": batch["atom"].bindingsite_center,
        "gt_center_batch": batch["atom"]["bindingsite_center_batch"],
    }
