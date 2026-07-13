from __future__ import annotations

import torch
from torch import Tensor, nn

from .backbone import Sparse2FWLCore, remap_legacy_core_state_dict


class Sparse2FWLPocketPredictor(nn.Module):
    """Whole-protein Sparse 2-FWL entry model with multiple virtual slots.

    Residues are grouped by protein. Every virtual node belongs to one protein,
    and its embedding slot is numbered locally within that protein.
    """

    def __init__(
        self,
        expected_virtual_nodes_per_graph: int | None = None,
        **core_kwargs,
    ) -> None:
        super().__init__()
        self.expected_virtual_nodes_per_graph = expected_virtual_nodes_per_graph
        self.core = Sparse2FWLCore(**core_kwargs)

    @property
    def input_features(self) -> int:
        return int(self.core.residue_input.in_features)

    @staticmethod
    def _residue_graph_id(
        edge_index_residue_virtual: Tensor, num_residues: int
    ) -> Tensor:
        residue_idx, virtual_idx = edge_index_residue_virtual
        sentinel = torch.iinfo(torch.long).max
        graph_id = torch.full(
            (num_residues,), sentinel, dtype=torch.long, device=residue_idx.device
        )
        graph_id.scatter_reduce_(
            0, residue_idx, virtual_idx, reduce="amin", include_self=True
        )
        if torch.any(graph_id == sentinel):
            raise ValueError("Every pure residue must have virtual edges.")
        return graph_id

    def _virtual_slot_ids(
        self,
        edge_index_residue_virtual: Tensor,
        num_residues: int,
        num_virtuals: int,
        virtual_batch: Tensor | None = None,
    ) -> Tensor:
        if virtual_batch is None:
            residue_graph_id = self._residue_graph_id(
                edge_index_residue_virtual, num_residues
            )
            virtual_batch = self._virtual_graph_ids(
                edge_index_residue_virtual, residue_graph_id, num_virtuals
            )
        slot_ids = torch.empty_like(virtual_batch)
        for graph_idx in virtual_batch.unique(sorted=True):
            members = torch.where(virtual_batch == graph_idx)[0]
            if (
                self.expected_virtual_nodes_per_graph is not None
                and members.numel() != self.expected_virtual_nodes_per_graph
            ):
                raise ValueError(
                    f"Protein {int(graph_idx)} has {members.numel()} virtual nodes; "
                    f"expected {self.expected_virtual_nodes_per_graph}."
                )
            slot_ids[members] = torch.arange(
                members.numel(), device=members.device, dtype=torch.long
            )
        return slot_ids

    @staticmethod
    def _virtual_graph_ids(
        edge_index_residue_virtual: Tensor,
        residue_graph_id: Tensor,
        num_virtuals: int,
    ) -> Tensor:
        residue_idx, virtual_idx = edge_index_residue_virtual
        sentinel = torch.iinfo(torch.long).max
        virtual_graph_id = torch.full(
            (num_virtuals,), sentinel, dtype=torch.long, device=virtual_idx.device
        )
        virtual_graph_id.scatter_reduce_(
            0,
            virtual_idx,
            residue_graph_id[residue_idx],
            reduce="amin",
            include_self=True,
        )
        if torch.any(virtual_graph_id == sentinel):
            raise ValueError("Every pure Sparse 2-FWL virtual node needs residue edges.")
        if not torch.equal(
            residue_graph_id[residue_idx], virtual_graph_id[virtual_idx]
        ):
            raise ValueError("A pure residue-virtual edge crosses protein boundaries.")
        return virtual_graph_id

    def forward(
        self,
        x_residue: Tensor,
        pos_residue: Tensor,
        x_virtual: Tensor,
        pos_virtual: Tensor,
        edge_index_residue_residue: Tensor,
        edge_index_residue_virtual: Tensor,
        edge_index_virtual_residue: Tensor,
        residue_batch: Tensor | None = None,
        virtual_batch: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        residue_graph_id = (
            self._residue_graph_id(
                edge_index_residue_virtual, x_residue.size(0)
            )
            if residue_batch is None
            else residue_batch.view(-1).long()
        )
        if residue_graph_id.numel() != x_residue.size(0):
            raise ValueError("residue_batch must have one entry per residue.")

        derived_virtual_batch = self._virtual_graph_ids(
            edge_index_residue_virtual,
            residue_graph_id,
            x_virtual.size(0),
        )
        if virtual_batch is None:
            virtual_graph_id = derived_virtual_batch
        else:
            virtual_graph_id = virtual_batch.view(-1).long()
            if not torch.equal(virtual_graph_id, derived_virtual_batch):
                raise ValueError("virtual_batch disagrees with residue-virtual edges.")

        virtual_slot_ids = self._virtual_slot_ids(
            edge_index_residue_virtual=edge_index_residue_virtual,
            num_residues=x_residue.size(0),
            num_virtuals=x_virtual.size(0),
            virtual_batch=virtual_graph_id,
        )
        return self.core(
            x_residue=x_residue,
            pos_residue=pos_residue,
            x_virtual=x_virtual,
            pos_virtual=pos_virtual,
            edge_index_residue_residue=edge_index_residue_residue,
            edge_index_residue_virtual=edge_index_residue_virtual,
            edge_index_virtual_residue=edge_index_virtual_residue,
            residue_graph_id=residue_graph_id,
            virtual_slot_ids=virtual_slot_ids,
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
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    # Compatibility delegates for topology diagnostics and existing tests.
    def _sparse_pair_set(
        self,
        edge_index_residue_residue,
        edge_index_residue_virtual,
        pos_residue,
        num_nodes,
        residue_batch=None,
    ):
        residue_graph_id = (
            self._residue_graph_id(edge_index_residue_virtual, num_nodes)
            if residue_batch is None
            else residue_batch
        )
        return self.core._sparse_pair_set(
            edge_index_residue_residue,
            pos_residue,
            num_nodes,
            residue_graph_id,
        )

    def _distance_topk_pairs(self, *args, **kwargs):
        return self.core._distance_topk_pairs(*args, **kwargs)

    def _pair_geometry(self, *args, **kwargs):
        return self.core._pair_geometry(*args, **kwargs)

    def _triangle_index(self, *args, **kwargs):
        return self.core._triangle_index(*args, **kwargs)

    def _triangle_geometry(self, *args, **kwargs):
        return self.core._triangle_geometry(*args, **kwargs)

    @property
    def rbf(self):
        return self.core.rbf


# Historical import retained while Hydra configs migrate to the explicit name.
Sparse2FWLVNEGNN = Sparse2FWLPocketPredictor

__all__ = ["Sparse2FWLPocketPredictor", "Sparse2FWLVNEGNN"]
