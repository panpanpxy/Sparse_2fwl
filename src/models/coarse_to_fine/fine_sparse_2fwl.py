from __future__ import annotations

import warnings
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch_geometric.utils import softmax

from src.models.sparse_2fwl.backbone import (
    Sparse2FWLCore,
    Sparse2FWLCoreFeatures,
    remap_legacy_core_state_dict,
)


@dataclass
class ProposalResidualCenterOutput:
    pred_centers: Tensor
    raw_delta: Tensor
    delta: Tensor
    attention: Tensor
    residual_gate: Tensor
    clip_mask: Tensor


@dataclass
class FineSparse2FWLOutput:
    segmentation_logits: Tensor
    pred_centers: Tensor
    virtual_features_for_conf: Tensor
    confidence_logits: Tensor
    initial_centers: Tensor
    raw_refinement_delta: Tensor
    refinement_delta: Tensor
    center_attention: Tensor
    residual_gate: Tensor
    refinement_clip_mask: Tensor

    def __iter__(self):
        """Preserve legacy four-value tuple unpacking."""
        yield self.segmentation_logits
        yield self.pred_centers
        yield self.virtual_features_for_conf
        yield self.confidence_logits

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> Tensor:
        return tuple(iter(self))[index]


class ProposalResidualCenterReadout(nn.Module):
    """Equivariant proposal residual built from scalar-gated relative vectors."""

    def __init__(
        self,
        hidden_features: int,
        num_rbf: int,
        max_refinement_distance: float,
        seg_guidance_weight: float = 0.5,
        seg_detach: bool = True,
        dropout: float = 0.0,
        activation: str = "silu",
        validate_attention: bool = False,
    ) -> None:
        super().__init__()
        if max_refinement_distance <= 0:
            raise ValueError("max_refinement_distance must be positive.")
        activations = {"silu": nn.SiLU, "relu": nn.ReLU, "gelu": nn.GELU}
        if activation.lower() not in activations:
            raise ValueError(f"Unsupported residual-readout activation: {activation}")
        act = activations[activation.lower()]
        edge_features = 2 * hidden_features + num_rbf
        self.attention_head = nn.Sequential(
            nn.Linear(edge_features, hidden_features),
            nn.Dropout(dropout),
            act(),
            nn.Linear(hidden_features, 1),
        )
        self.residual_scalar_head = nn.Sequential(
            nn.Linear(edge_features, hidden_features),
            nn.Dropout(dropout),
            act(),
            nn.Linear(hidden_features, 1),
        )
        final_linear = next(
            module
            for module in reversed(list(self.residual_scalar_head.modules()))
            if isinstance(module, nn.Linear)
        )
        nn.init.zeros_(final_linear.weight)
        nn.init.zeros_(final_linear.bias)
        self.max_refinement_distance = float(max_refinement_distance)
        self.seg_guidance_weight = float(seg_guidance_weight)
        self.seg_detach = bool(seg_detach)
        self.validate_attention = bool(validate_attention)

    def forward(
        self,
        residue_features: Tensor,
        virtual_features: Tensor,
        residue_pos: Tensor,
        initial_virtual_pos: Tensor,
        edge_index_residue_virtual: Tensor,
        distance_rbf: Tensor,
        segmentation_logits: Tensor,
    ) -> ProposalResidualCenterOutput:
        residue_idx, virtual_idx = edge_index_residue_virtual
        edge_features = torch.cat(
            [
                virtual_features[virtual_idx],
                residue_features[residue_idx],
                distance_rbf,
            ],
            dim=-1,
        )
        attention_logits = self.attention_head(edge_features).squeeze(-1)
        seg_prob = torch.sigmoid(segmentation_logits).squeeze(-1)
        seg_for_center = seg_prob.detach() if self.seg_detach else seg_prob
        attention_logits = attention_logits + self.seg_guidance_weight * torch.log(
            seg_for_center[residue_idx].clamp_min(1e-6)
        )
        attention = softmax(
            attention_logits,
            virtual_idx,
            num_nodes=virtual_features.size(0),
        )
        if self.validate_attention:
            attention_sum = attention.new_zeros(virtual_features.size(0))
            attention_sum.index_add_(0, virtual_idx, attention)
            if not torch.allclose(
                attention_sum,
                torch.ones_like(attention_sum),
                atol=1e-5,
                rtol=1e-5,
            ):
                raise RuntimeError("Fine center attention is not candidate-local normalized.")

        residual_gate = torch.tanh(self.residual_scalar_head(edge_features))
        relative = (
            residue_pos[residue_idx] - initial_virtual_pos[virtual_idx]
        )
        edge_delta = attention.unsqueeze(-1) * residual_gate * relative
        raw_delta = initial_virtual_pos.new_zeros(initial_virtual_pos.shape)
        raw_delta.index_add_(
            0,
            virtual_idx,
            edge_delta.to(dtype=raw_delta.dtype),
        )
        raw_norm = raw_delta.norm(dim=-1, keepdim=True)
        scale = (self.max_refinement_distance / raw_norm.clamp_min(1e-8)).clamp(
            max=1.0
        )
        delta = raw_delta * scale
        return ProposalResidualCenterOutput(
            pred_centers=initial_virtual_pos + delta,
            raw_delta=raw_delta,
            delta=delta,
            attention=attention,
            residual_gate=residual_gate,
            clip_mask=raw_norm.squeeze(-1) > self.max_refinement_distance,
        )


class FineSparse2FWLRefiner(nn.Module):
    """Candidate-specific entry with true proposal-center residual refinement."""

    def __init__(
        self,
        center_readout_type: str = "proposal_residual",
        center_seg_guidance_weight: float = 0.5,
        center_seg_detach: bool = True,
        max_refinement_distance_angstrom: float = 8.0,
        residual_readout_dropout: float = 0.0,
        validate_center_attention: bool = False,
        use_center_offset: bool | None = None,
        max_center_offset: float | None = None,
        center_use_initial_virtual_pos: bool | None = None,
        **core_kwargs,
    ) -> None:
        super().__init__()
        if center_readout_type != "proposal_residual":
            raise ValueError("FineSparse2FWLRefiner requires proposal_residual readout.")
        if max_refinement_distance_angstrom <= 0:
            raise ValueError("max_refinement_distance_angstrom must be positive.")
        legacy = {
            "use_center_offset": use_center_offset,
            "max_center_offset": max_center_offset,
            "center_use_initial_virtual_pos": center_use_initial_virtual_pos,
        }
        if any(value is not None for value in legacy.values()):
            warnings.warn(
                "Legacy fine center-offset options are ignored by proposal_residual.",
                DeprecationWarning,
                stacklevel=2,
            )
        hidden_features = int(core_kwargs["hidden_features"])
        num_rbf = int(core_kwargs.get("num_rbf", 16))
        self.core = Sparse2FWLCore(**core_kwargs)
        # Fine crop/readout coordinates are physical Angstrom coordinates. No
        # scaling_factor conversion is applied here.
        self.max_refinement_distance_angstrom = float(
            max_refinement_distance_angstrom
        )
        self.center_readout = ProposalResidualCenterReadout(
            hidden_features=hidden_features,
            num_rbf=num_rbf,
            max_refinement_distance=self.max_refinement_distance_angstrom,
            seg_guidance_weight=center_seg_guidance_weight,
            seg_detach=center_seg_detach,
            dropout=residual_readout_dropout,
            validate_attention=validate_center_attention,
        )

    @property
    def input_features(self) -> int:
        return int(self.core.residue_input.in_features)

    @staticmethod
    def _validate_candidate_graphs(
        residue_batch: Tensor,
        virtual_batch: Tensor,
        edge_index_residue_virtual: Tensor,
        num_residues: int,
        num_virtuals: int,
    ) -> None:
        residue_batch = residue_batch.view(-1).long()
        virtual_batch = virtual_batch.view(-1).long()
        if residue_batch.numel() != num_residues:
            raise ValueError("Fine residue_batch must align with copied residues.")
        if virtual_batch.numel() != num_virtuals:
            raise ValueError("Fine virtual_batch must align with candidate virtuals.")
        if torch.unique(virtual_batch).numel() != num_virtuals:
            raise ValueError("Every fine candidate graph must contain one virtual node.")
        residue_idx, virtual_idx = edge_index_residue_virtual
        if not torch.equal(residue_batch[residue_idx], virtual_batch[virtual_idx]):
            raise ValueError("A fine residue-virtual edge crosses candidate graphs.")
        if torch.any(torch.bincount(residue_idx, minlength=num_residues) != 1):
            raise ValueError("Every copied fine residue must connect to one virtual.")
        if torch.any(torch.bincount(virtual_idx, minlength=num_virtuals) == 0):
            raise ValueError("Every fine candidate virtual must have crop residues.")

    def forward(
        self,
        x_residue: Tensor,
        pos_residue: Tensor,
        x_virtual: Tensor,
        pos_virtual: Tensor,
        edge_index_residue_residue: Tensor,
        edge_index_residue_virtual: Tensor,
        edge_index_virtual_residue: Tensor,
        residue_batch: Tensor,
        virtual_batch: Tensor,
        virtual_slot_ids: Tensor,
        original_residue_index: Tensor | None = None,
    ) -> FineSparse2FWLOutput:
        self._validate_candidate_graphs(
            residue_batch,
            virtual_batch,
            edge_index_residue_virtual,
            x_residue.size(0),
            x_virtual.size(0),
        )
        if original_residue_index is not None and original_residue_index.numel() != x_residue.size(0):
            raise ValueError("original_residue_index must align with copied residues.")
        features = self.core(
            x_residue=x_residue,
            pos_residue=pos_residue,
            x_virtual=x_virtual,
            pos_virtual=pos_virtual,
            edge_index_residue_residue=edge_index_residue_residue,
            edge_index_residue_virtual=edge_index_residue_virtual,
            edge_index_virtual_residue=edge_index_virtual_residue,
            residue_graph_id=residue_batch,
            virtual_slot_ids=virtual_slot_ids,
            return_core_features=True,
        )
        if not isinstance(features, Sparse2FWLCoreFeatures):
            raise RuntimeError("Sparse2FWLCore did not return final shared features.")
        center = self.center_readout(
            residue_features=features.residue_features,
            virtual_features=features.virtual_features,
            residue_pos=pos_residue,
            initial_virtual_pos=pos_virtual,
            edge_index_residue_virtual=edge_index_residue_virtual,
            distance_rbf=features.distance_rbf,
            segmentation_logits=features.segmentation_logits,
        )

        center_context = features.virtual_features.new_zeros(
            features.virtual_features.shape
        )
        center_context.index_add_(
            0,
            features.virtual_idx,
            features.residue_features[features.residue_idx].to(
                dtype=center_context.dtype
            )
            * center.attention.to(dtype=center_context.dtype).unsqueeze(-1),
        )
        virtual_features_for_conf = self.core.center_context_norm(
            features.virtual_features
            + self.core.center_context_update(
                torch.cat([features.virtual_features, center_context], dim=-1)
            )
        )
        confidence_logits = self.core.confidence_head(virtual_features_for_conf)
        return FineSparse2FWLOutput(
            segmentation_logits=features.segmentation_logits,
            pred_centers=center.pred_centers,
            virtual_features_for_conf=virtual_features_for_conf,
            confidence_logits=confidence_logits,
            initial_centers=pos_virtual,
            raw_refinement_delta=center.raw_delta,
            refinement_delta=center.delta,
            center_attention=center.attention,
            residual_gate=center.residual_gate,
            refinement_clip_mask=center.clip_mask,
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        remap_legacy_core_state_dict(self.core, state_dict, prefix)
        center_prefix = f"{prefix}center_readout."
        if not any(key.startswith(center_prefix) for key in state_dict):
            for key, value in self.center_readout.state_dict().items():
                state_dict[f"{center_prefix}{key}"] = value.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


__all__ = [
    "FineSparse2FWLOutput",
    "FineSparse2FWLRefiner",
    "ProposalResidualCenterOutput",
    "ProposalResidualCenterReadout",
]
