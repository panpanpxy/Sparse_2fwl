from __future__ import annotations

import warnings

import torch
from torch import Tensor, nn


class CoarseToFineSparse2FWL(nn.Module):
    """Build independent proposal crops and run the shared Sparse 2-FWL backbone.

    ``init_centers`` is the single source of truth for crop membership, the one
    virtual coordinate in each crop, and all virtual-residue geometry.
    """

    def __init__(
        self,
        backbone: nn.Module,
        top_k: int = 8,
        crop_radius: float = 16.0,
        virtual_nodes_per_crop: int = 1,
        validate_top_k: bool = True,
        candidate_feature_dim: int | None = None,
    ) -> None:
        super().__init__()
        if virtual_nodes_per_crop != 1:
            raise ValueError("Fine-stage crops require exactly one virtual node.")
        self.backbone = backbone
        self.top_k = top_k
        self.crop_radius = crop_radius
        self.virtual_nodes_per_crop = virtual_nodes_per_crop
        self.validate_top_k = validate_top_k
        input_features = int(backbone.input_features)
        self.fine_virtual_initializer = nn.Linear(input_features + 1, input_features)
        self.candidate_feature_projection = (
            nn.Linear(candidate_feature_dim, input_features, bias=False)
            if candidate_feature_dim is not None
            else None
        )
        self.register_buffer("empty_crop_fallback_count", torch.zeros((), dtype=torch.long))

    @staticmethod
    def _candidate_slot_ids(candidate_batch: Tensor) -> Tensor:
        slot_ids = torch.empty_like(candidate_batch)
        for protein_idx in candidate_batch.unique(sorted=True):
            members = torch.where(candidate_batch == protein_idx)[0]
            slot_ids[members] = torch.arange(
                members.numel(), device=members.device, dtype=torch.long
            )
        return slot_ids

    def _build_crops(
        self,
        residue_x: Tensor,
        residue_pos: Tensor,
        residue_batch: Tensor,
        residue_edge_index: Tensor,
        init_centers: Tensor,
        init_center_batch: Tensor,
        init_center_scores: Tensor | None,
        init_center_features: Tensor | None,
        original_residue_index: Tensor | None,
    ) -> dict[str, Tensor]:
        device = residue_pos.device
        num_residues = residue_pos.size(0)
        original = (
            torch.arange(num_residues, device=device)
            if original_residue_index is None
            else original_residue_index.view(-1).long()
        )
        score = (
            residue_x.new_zeros(init_centers.size(0))
            if init_center_scores is None
            else init_center_scores.view(-1).to(dtype=residue_x.dtype)
        )

        x_parts: list[Tensor] = []
        pos_parts: list[Tensor] = []
        global_parts: list[Tensor] = []
        original_parts: list[Tensor] = []
        crop_parts: list[Tensor] = []
        protein_parts: list[Tensor] = []
        rr_parts: list[Tensor] = []
        rv_parts: list[Tensor] = []
        crop_counts: list[int] = []
        fallback_flags: list[bool] = []
        offset = 0

        src_global, dst_global = residue_edge_index
        for crop_idx in range(init_centers.size(0)):
            protein_idx = init_center_batch[crop_idx]
            protein_idx_int = int(protein_idx.item())
            protein_residues = torch.where(residue_batch == protein_idx)[0]
            if protein_residues.numel() == 0:
                raise ValueError(f"Candidate {crop_idx} references an empty protein graph.")
            distances = torch.norm(
                residue_pos[protein_residues] - init_centers[crop_idx], dim=-1
            )
            selected = protein_residues[distances <= self.crop_radius]
            fallback = selected.numel() == 0
            if fallback:
                selected = protein_residues[distances.argmin()].view(1)
                self.empty_crop_fallback_count.add_(1)
                warnings.warn(
                    f"Fine crop {crop_idx} was empty; included its nearest residue.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            local = torch.arange(offset, offset + selected.numel(), device=device)
            global_to_local = torch.full(
                (num_residues,), -1, dtype=torch.long, device=device
            )
            global_to_local[selected] = local
            edge_mask = (
                (global_to_local[src_global] >= 0)
                & (global_to_local[dst_global] >= 0)
            )
            if edge_mask.any():
                rr_parts.append(
                    torch.stack(
                        [
                            global_to_local[src_global[edge_mask]],
                            global_to_local[dst_global[edge_mask]],
                        ]
                    )
                )
            rv_parts.append(
                torch.stack([local, torch.full_like(local, crop_idx)])
            )
            x_parts.append(residue_x[selected])
            pos_parts.append(residue_pos[selected])
            global_parts.append(selected)
            original_parts.append(original[selected])
            crop_parts.append(torch.full_like(local, crop_idx))
            protein_parts.append(torch.full_like(local, protein_idx_int))
            crop_counts.append(selected.numel())
            fallback_flags.append(fallback)
            offset += selected.numel()

        x_local = torch.cat(x_parts)
        pos_local = torch.cat(pos_parts)
        crop_id = torch.cat(crop_parts)
        edge_rv = torch.cat(rv_parts, dim=1)
        edge_rr = (
            torch.cat(rr_parts, dim=1)
            if rr_parts
            else torch.empty((2, 0), dtype=torch.long, device=device)
        )
        crop_sum = x_local.new_zeros((init_centers.size(0), x_local.size(-1)))
        crop_sum.index_add_(0, crop_id, x_local)
        crop_count_tensor = torch.tensor(crop_counts, device=device, dtype=x_local.dtype)
        crop_mean = crop_sum / crop_count_tensor.unsqueeze(-1)
        x_virtual = self.fine_virtual_initializer(
            torch.cat([crop_mean, torch.sigmoid(score).unsqueeze(-1)], dim=-1)
        )
        if init_center_features is not None:
            if init_center_features.size(0) != init_centers.size(0):
                raise ValueError("init_center_features must align with init_centers.")
            if self.candidate_feature_projection is None:
                raise ValueError(
                    "Set candidate_feature_dim when init_center_features are provided."
                )
            x_virtual = x_virtual + self.candidate_feature_projection(init_center_features)

        local_distance = torch.norm(pos_local - init_centers[crop_id], dim=-1)

        return {
            "x_residue": x_local,
            "pos_residue": pos_local,
            "x_virtual": x_virtual,
            "pos_virtual": init_centers,
            "edge_index_residue_residue": edge_rr,
            "edge_index_residue_virtual": edge_rv,
            "edge_index_virtual_residue": edge_rv.flip(0),
            "residue_crop_batch": crop_id,
            "virtual_crop_batch": torch.arange(init_centers.size(0), device=device),
            "virtual_to_protein_batch": init_center_batch,
            "candidate_slot_id": self._candidate_slot_ids(init_center_batch),
            "local_to_global_residue": torch.cat(global_parts),
            "local_to_original_residue": torch.cat(original_parts),
            "local_to_protein_batch": torch.cat(protein_parts),
            "local_to_candidate": crop_id,
            "crop_residue_counts": torch.tensor(crop_counts, device=device),
            "empty_crop_fallback": torch.tensor(fallback_flags, device=device),
            "num_proteins": init_center_batch.unique().numel(),
            "num_crop_graphs": init_centers.new_tensor(init_centers.size(0), dtype=torch.long),
            "num_fine_virtual_nodes": init_centers.new_tensor(
                init_centers.size(0), dtype=torch.long
            ),
            "residue_virtual_edge_count": init_centers.new_tensor(
                edge_rv.size(1), dtype=torch.long
            ),
            "maximum_crop_distance": local_distance.max(),
            "cross_protein_edge_violations": init_centers.new_zeros((), dtype=torch.long),
            "cross_crop_edge_violations": init_centers.new_zeros((), dtype=torch.long),
        }

    def forward(
        self,
        residue_x: Tensor,
        residue_pos: Tensor,
        residue_batch: Tensor,
        residue_edge_index: Tensor,
        init_centers: Tensor,
        init_center_batch: Tensor,
        init_center_scores: Tensor | None = None,
        init_center_features: Tensor | None = None,
        original_residue_index: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if init_centers.ndim != 2 or init_centers.size(-1) != 3:
            raise ValueError("init_centers must have shape [num_candidates, 3].")
        if init_centers.shape[0] != init_center_batch.shape[0]:
            raise ValueError("init_centers and init_center_batch must align.")
        if init_center_scores is not None and init_center_scores.numel() != init_centers.size(0):
            raise ValueError("init_center_scores must have one value per anchor.")
        if residue_x.size(0) != residue_pos.size(0) or residue_batch.numel() != residue_pos.size(0):
            raise ValueError("Residue features, positions, and batch must align.")
        init_center_batch = init_center_batch.view(-1).long()
        if self.validate_top_k:
            counts = torch.bincount(init_center_batch)
            if counts.numel() == 0 or not torch.all(counts == self.top_k):
                raise ValueError(f"Every protein must provide exactly top_k={self.top_k} anchors.")

        crops = self._build_crops(
            residue_x,
            residue_pos,
            residue_batch.view(-1).long(),
            residue_edge_index,
            init_centers,
            init_center_batch,
            init_center_scores,
            init_center_features,
            original_residue_index,
        )
        outputs = self.backbone(
            x_residue=crops["x_residue"],
            pos_residue=crops["pos_residue"],
            x_virtual=crops["x_virtual"],
            pos_virtual=crops["pos_virtual"],
            edge_index_residue_residue=crops["edge_index_residue_residue"],
            edge_index_residue_virtual=crops["edge_index_residue_virtual"],
            edge_index_virtual_residue=crops["edge_index_virtual_residue"],
            residue_batch=crops["residue_crop_batch"],
            virtual_batch=crops["virtual_crop_batch"],
            virtual_slot_ids=crops["candidate_slot_id"],
            original_residue_index=crops["local_to_original_residue"],
        )
        crops.update(
            {
                "segmentation_logits": outputs.segmentation_logits,
                "pred_centers": outputs.pred_centers,
                "virtual_features": outputs.virtual_features_for_conf,
                "confidence_logits": outputs.confidence_logits,
                "initial_centers": outputs.initial_centers,
                "raw_refinement_delta": outputs.raw_refinement_delta,
                "refinement_delta": outputs.refinement_delta,
                "center_attention": outputs.center_attention,
                "residual_gate": outputs.residual_gate,
                "refinement_clip_mask": outputs.refinement_clip_mask,
            }
        )
        return crops
