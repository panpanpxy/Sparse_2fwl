# src/models/coarse_to_fine/coarse_egnn_seg.py

from __future__ import annotations

import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import MeanAggregation

from src.models.vnegnn.vnegnn import EGNNLayer


class CoarseEGNNSegmentation(nn.Module):
    """
    Whole-protein EGNN for residue-level pocket probability.

    This model does NOT directly learn K query centers.
    Coarse centers are extracted later by clustering residue probabilities.
    """

    def __init__(
        self,
        input_features: int,
        node_features: int = 128,
        edge_features: int = 1,
        hidden_features: int = 128,
        out_features: int = 128,
        num_layers: int = 5,
        dropout: float = 0.1,
        act: type[nn.Module] = nn.SiLU,
        node_aggr=MeanAggregation,
        cord_aggr=MeanAggregation,
        residual: bool = True,
        update_coords: bool = True,
        norm_coords: bool = True,
        norm_coors_scale_init: float = 1e-2,
        norm_feats: bool = True,
        initialization_gain: float = 1.0,
    ):
        super().__init__()

        self.input_mapping = nn.Linear(input_features, node_features)

        self.layers = nn.ModuleList(
            [
                EGNNLayer(
                    node_features=node_features,
                    edge_features=edge_features,
                    hidden_features=hidden_features,
                    out_features=out_features,
                    act=act,
                    dropout=dropout,
                    node_aggr=node_aggr,
                    cord_aggr=cord_aggr,
                    residual=residual,
                    update_coords=update_coords,
                    norm_coords=norm_coords,
                    norm_coors_scale_init=norm_coors_scale_init,
                    norm_feats=norm_feats,
                    initialization_gain=initialization_gain,
                )
                for _ in range(num_layers)
            ]
        )

        self.seg_head = nn.Sequential(
            nn.Linear(out_features, out_features),
            nn.Dropout(dropout),
            act(),
            nn.Linear(out_features, 1),
        )

    def forward(
        self,
        x_atom: Tensor,
        pos_atom: Tensor,
        edge_index_atom_atom: Tensor,
        batch_atom: Tensor | None = None,
    ) -> dict[str, Tensor]:
        h = self.input_mapping(x_atom)
        pos = pos_atom

        for layer in self.layers:
            h, pos = layer(
                x=h,
                pos=pos,
                edge_index=edge_index_atom_atom,
            )

        seg_logits = self.seg_head(h)
        seg_prob = seg_logits.sigmoid()

        return {
            "seg_logits": seg_logits,
            "seg_prob": seg_prob,
            "residue_features": h,
            "residue_pos": pos,
        }
