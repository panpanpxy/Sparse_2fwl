# src/models/coarse_to_fine/coarse_egnn.py

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import MeanAggregation, SumAggregation
from torch_geometric.utils import softmax, scatter

from src.models.vnegnn.vnegnn import EGNNLayer


class CoarseEGNNProposal(nn.Module):
    """
    Whole-protein EGNN coarse proposal network.

    Input:
        x_atom:      [N, input_features]
        pos_atom:    [N, 3]
        edge_index:  [2, E]
        batch_atom:  [N]

    Output:
        seg_logits:          [N, 1]
        coarse_centers:      [B, K, 3]
        coarse_confidence:   [B, K, 1]
        coarse_features:     [B, K, hidden_dim]
        residue_features:    [N, hidden_dim]
        residue_pos:         [N, 3]
    """

    def __init__(
        self,
        input_features: int,
        node_features: int = 128,
        edge_features: int = 1,
        hidden_features: int = 128,
        out_features: int = 128,
        num_layers: int = 4,
        num_candidates: int = 16,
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
        use_residue_prob_in_attention: bool = True,
    ):
        super().__init__()

        self.num_candidates = num_candidates
        self.use_residue_prob_in_attention = use_residue_prob_in_attention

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

        self.query = nn.Parameter(torch.randn(num_candidates, out_features))

        att_in_dim = out_features * 2 + 1 if use_residue_prob_in_attention else out_features * 2
        self.att_mlp = nn.Sequential(
            nn.Linear(att_in_dim, out_features),
            nn.Dropout(dropout),
            act(),
            nn.Linear(out_features, 1),
        )

        self.confidence_mlp = nn.Sequential(
            nn.Linear(out_features * 2, out_features),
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
        if batch_atom is None:
            batch_atom = x_atom.new_zeros(x_atom.size(0), dtype=torch.long)

        h = self.input_mapping(x_atom)
        pos = pos_atom

        for layer in self.layers:
            h, pos = layer(
                x=h,
                pos=pos,
                edge_index=edge_index_atom_atom,
            )

        seg_logits = self.seg_head(h)
        seg_prob = torch.sigmoid(seg_logits)

        num_nodes = h.size(0)
        num_graphs = int(batch_atom.max().item()) + 1
        k = self.num_candidates

        node_idx = torch.arange(num_nodes, device=h.device).repeat(k)
        query_idx = torch.arange(k, device=h.device).repeat_interleave(num_nodes)

        # Segment id for candidate k in graph b:
        # segment = b * K + k
        segment = batch_atom[node_idx] * k + query_idx

        q = self.query[query_idx]
        h_rep = h[node_idx]

        if self.use_residue_prob_in_attention:
            att_input = torch.cat([q, h_rep, seg_prob[node_idx]], dim=-1)
        else:
            att_input = torch.cat([q, h_rep], dim=-1)

        att_logits = self.att_mlp(att_input).squeeze(-1)
        att_weight = softmax(att_logits, segment)

        centers_flat = scatter(
            att_weight.unsqueeze(-1) * pos[node_idx],
            segment,
            dim=0,
            dim_size=num_graphs * k,
            reduce="sum",
        )

        features_flat = scatter(
            att_weight.unsqueeze(-1) * h[node_idx],
            segment,
            dim=0,
            dim_size=num_graphs * k,
            reduce="sum",
        )

        query_flat = self.query.unsqueeze(0).expand(num_graphs, k, -1).reshape(num_graphs * k, -1)
        confidence_logits_flat = self.confidence_mlp(torch.cat([query_flat, features_flat], dim=-1))

        coarse_centers = centers_flat.view(num_graphs, k, 3)
        coarse_features = features_flat.view(num_graphs, k, -1)
        coarse_confidence = confidence_logits_flat.view(num_graphs, k, 1)

        return {
            "seg_logits": seg_logits,
            "seg_prob": seg_prob,
            "coarse_centers": coarse_centers,
            "coarse_confidence": coarse_confidence,
            "coarse_features": coarse_features,
            "residue_features": h,
            "residue_pos": pos,
        }
