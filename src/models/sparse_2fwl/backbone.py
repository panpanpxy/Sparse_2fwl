from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn
from torch_geometric.utils import softmax


def remap_legacy_core_state_dict(
    core: nn.Module, state_dict: dict[str, Tensor], prefix: str
) -> None:
    """Translate pre-entry-split parameter keys in-place during checkpoint load."""
    for core_key in core.state_dict().keys():
        legacy_key = f"{prefix}{core_key}"
        current_key = f"{prefix}core.{core_key}"
        if legacy_key in state_dict and current_key not in state_dict:
            state_dict[current_key] = state_dict.pop(legacy_key)


@dataclass
class Sparse2FWLCoreFeatures:
    """Task-agnostic final states before a center/confidence readout."""

    segmentation_logits: Tensor
    residue_features: Tensor
    pair_context: Tensor
    virtual_features: Tensor
    residue_idx: Tensor
    virtual_idx: Tensor
    distance_rbf: Tensor


def _mlp(
    in_features: int,
    hidden_features: int,
    out_features: int,
    act: Callable[[], nn.Module],
    dropout: float,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_features, hidden_features),
        nn.Dropout(dropout),
        act(),
        nn.Linear(hidden_features, out_features),
    )


def _index_mean(
    x: Tensor,
    index: Tensor,
    dim_size: int,
    inverse_counts: Tensor | None = None,
) -> Tensor:
    """Mean-pool rows of ``x`` by ``index``.

    ``inverse_counts`` is topology-dependent but layer-independent. Passing it
    avoids rebuilding the same count tensor in every message-passing layer.
    """
    out = x.new_zeros(dim_size, x.shape[-1])
    out.index_add_(0, index, x)
    if inverse_counts is None:
        counts = torch.bincount(index, minlength=dim_size).clamp_min(1)
        inverse_counts = counts.to(dtype=x.dtype).reciprocal().unsqueeze(-1)
    return out * inverse_counts.to(dtype=out.dtype)


class GaussianRBF(nn.Module):
    def __init__(self, num_rbf: int, cutoff: float):
        super().__init__()
        centers = torch.linspace(0.0, cutoff, num_rbf)
        self.register_buffer("centers", centers)
        self.gamma = float(num_rbf) / cutoff

    def forward(self, distances: Tensor) -> Tensor:
        return torch.exp(-self.gamma * (distances.unsqueeze(-1) - self.centers) ** 2)


class SparseTriangleLayer(nn.Module):
    """Sparse 2-FWL pair/residue update followed by residue-to-virtual update.
    message-passing block, each layer update pair features Hij, residue features hi and virtual node features vk


    """

    def __init__(
        self,
        hidden_features: int,
        pair_geometry_features: int,
        triangle_geometry_features: int,
        num_rbf: int,
        act: Callable[[], nn.Module],
        dropout: float,
        triangle_chunk_size: int,
    ):
        super().__init__()
        h = hidden_features
        # tau_ijk already contains triangle distances/angles. Do not repeat
        # g_ik, g_kj, or g_ij in the triangle message input.
        triangle_input = 3 * h + triangle_geometry_features
        attention_input = 3 * h + triangle_geometry_features
        self.triangle_message = _mlp(triangle_input, h, h, act, dropout)
        self.triangle_attention = _mlp(attention_input, h, 1, act, dropout)
        self.pair_update = _mlp(2 * h + pair_geometry_features, h, h, act, dropout)
        self.pair_norm = nn.LayerNorm(h)

        self.residue_update = _mlp(2 * h, h, h, act, dropout)
        self.residue_norm = nn.LayerNorm(h)

        virtual_input = 3 * h + num_rbf
        self.virtual_message = _mlp(virtual_input, h, h, act, dropout)
        self.virtual_attention = _mlp(virtual_input, h, 1, act, dropout)
        self.virtual_update = _mlp(2 * h, h, h, act, dropout)
        self.virtual_norm = nn.LayerNorm(h)
        self.triangle_chunk_size = triangle_chunk_size

    def forward(
        self,
        residue_features: Tensor,
        pair_features: Tensor,
        pair_geometry: Tensor,
        pair_src: Tensor,
        pair_inverse_counts: Tensor,
        triangle_pair_ik: Tensor,
        triangle_pair_kj: Tensor,
        triangle_pair_ij: Tensor,
        triangle_geometry: Tensor,
        virtual_features: Tensor,
        residue_idx: Tensor,
        virtual_idx: Tensor,
        virtual_edge_rbf: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if triangle_pair_ij.numel() > 0:
            attention_logits = []
            for triangle_slice in self._triangle_slices(triangle_pair_ij.numel()):
                #builds the input for the attention score
                attention_input = torch.cat(
                    [
                        pair_features[triangle_pair_ik[triangle_slice]],#H_ik
                        pair_features[triangle_pair_kj[triangle_slice]],#H_kj
                        pair_features[triangle_pair_ij[triangle_slice]],#H_ij
                        triangle_geometry[triangle_slice],#\tau_ijk
                    ],
                    dim=-1,
                )
                attention_logits.append(
                    self.triangle_attention(attention_input).squeeze(-1)
                )
            #get alpha_ijk
            triangle_alpha = softmax(
                torch.cat(attention_logits),
                triangle_pair_ij,
                num_nodes=pair_features.shape[0],
            )
            pair_messages = pair_features.new_zeros(pair_features.shape)
            for triangle_slice in self._triangle_slices(triangle_pair_ij.numel()):
                triangle_input = torch.cat(
                    [
                        pair_features[triangle_pair_ik[triangle_slice]],  # H_ik
                        pair_features[triangle_pair_kj[triangle_slice]],  # H_kj
                        pair_features[triangle_pair_ij[triangle_slice]],  # H_ij
                        triangle_geometry[triangle_slice],                # tau_ijk
                    ],
                    dim=-1,
                )
                #triangle_message =T_ijk=MLP([H_ik, H_kj, H_ij, tau_ijk])
                triangle_messages = self.triangle_message(triangle_input)
                #weighted_triangle_message: \alpha_ijk * T_ijk
                triangle_weight = triangle_alpha[triangle_slice].to(
                    dtype=pair_messages.dtype
                )
                weighted_triangle_messages = (
                    triangle_messages.to(dtype=pair_messages.dtype)
                    * triangle_weight.unsqueeze(-1)
                )
                # M_ij = sum_k alpha_ijk * T_ijk. In-place accumulation avoids
                # allocating a full |P| x hidden tensor for every chunk.
                pair_messages.index_add_(
                    0,
                    triangle_pair_ij[triangle_slice],
                    weighted_triangle_messages,
                )
        else:
            pair_messages = torch.zeros_like(pair_features)
        #pair_features: H_ij, pair messages: M_ij, pair_geometry: \g_ij
        pair_delta = self.pair_update(
            torch.cat([pair_features, pair_messages, pair_geometry], dim=-1)
        )
        #update H_ij >>=MLP(H_ij + \Delta H_ij)
        pair_features = self.pair_norm(pair_features + pair_delta)
        #the updated pair states are pooled back to residue-level representations q_i
        pair_context = _index_mean(
            pair_features,
            pair_src,
            dim_size=residue_features.shape[0],
            inverse_counts=pair_inverse_counts,
        )
        #update h^{l+1}_i
        residue_features = self.residue_norm(
            residue_features
            + self.residue_update(torch.cat([residue_features, pair_context], dim=-1))
        )

        # Coordinates are fixed during message passing, so this RBF is computed
        # once in the outer forward and reused by all layers.
        virtual_input = torch.cat(
            [
                virtual_features[virtual_idx],
                residue_features[residue_idx],
                pair_context[residue_idx],
                virtual_edge_rbf,
            ],
            dim=-1,
        )
        virtual_messages = self.virtual_message(virtual_input)
        virtual_alpha = softmax(
            self.virtual_attention(virtual_input).squeeze(-1),
            virtual_idx,
            num_nodes=virtual_features.shape[0],
        )
        virtual_weight = virtual_alpha.to(dtype=virtual_features.dtype)
        weighted_virtual_messages = (
            virtual_messages.to(dtype=virtual_features.dtype)
            * virtual_weight.unsqueeze(-1)
        )
        virtual_context = virtual_features.new_zeros(virtual_features.shape)
        virtual_context.index_add_(0, virtual_idx, weighted_virtual_messages)
        #update v_k
        virtual_features = self.virtual_norm(
            virtual_features
            + self.virtual_update(
                torch.cat([virtual_features, virtual_context], dim=-1)
            )
        )

        # Virtual-node coordinates are fixed during message passing. Pocket
        # centers are predicted by the final segmentation-guided readout.
        return residue_features, pair_features, virtual_features

    def _triangle_slices(self, num_triangles: int):
        chunk_size = max(1, self.triangle_chunk_size)
        for start in range(0, num_triangles, chunk_size):
            yield slice(start, min(start + chunk_size, num_triangles))


class Sparse2FWLCore(nn.Module):
    """Shared Sparse 2-FWL computation for an explicitly grouped graph batch.

    Inputs are residue-level tensors: one node per protein residue, residue
    representative coordinates such as C-alpha coordinates, and precomputed
    spatial residue-residue edges. ``edge_index_residue_residue`` is expected to
    contain spatial pairs from preprocessing, for example C-alpha radius edges
    with an 8-12 Angstrom cutoff.

    The model adds self-pairs and per-graph distance TopK pairs to those
    precomputed spatial pairs. Pair states are updated through non-degenerate
    sparse triangles only, giving O(|P| * k_t) rather than dense O(N^3) 2-FWL.
    Virtual-node features are updated by residue/pair-context messages in each
    layer. Pocket centers are predicted once at the end by a segmentation-guided
    equivariant attention readout over fixed residue coordinates.
    """

    def __init__(
        self,
        input_features: int,
        hidden_features: int,
        num_layers: int,
        act: Callable[[], nn.Module],
        dropout: float = 0.1,
        num_rbf: int = 16,
        distance_cutoff: float = 12.0,
        triangle_cutoff: float = 2.4,
        k_p: int = 24,
        k_t: int = 8,
        coordinate_step: float = 0.1,
        coordinate_scale_init: float = 0.01,
        max_coordinate_update: float = 0.2,
        triangle_chunk_size: int = 16384,
        triangle_index_chunk_size: int = 1024,
        center_seg_guidance_weight: float = 1.0,
        center_seg_detach: bool = True,
        center_use_initial_virtual_pos: bool = True,
        debug_center_readout: bool = False,
        use_center_offset: bool = True,
        max_center_offset: float = 0.6,
        center_offset_init_zero: bool = True,
        use_virtual_slot_embedding: bool = True,
        max_virtual_slots: int = 64,
        weight_share: bool = False,
        max_triangles=None,
    ):
        super().__init__()
        # Kept as no-op constructor arguments so older Hydra overrides fail less
        # often; virtual coordinates are no longer updated inside layers.
        _ = (coordinate_step, coordinate_scale_init, max_coordinate_update)
        self.triangle_cutoff = triangle_cutoff
        self.triangle_index_chunk_size = triangle_index_chunk_size
        self.center_seg_guidance_weight = center_seg_guidance_weight
        self.center_seg_detach = center_seg_detach
        self.center_use_initial_virtual_pos = center_use_initial_virtual_pos
        self.debug_center_readout = debug_center_readout
        self.use_center_offset = use_center_offset
        self.max_center_offset = max_center_offset
        self.center_offset_init_zero = center_offset_init_zero
        self.use_virtual_slot_embedding = use_virtual_slot_embedding
        self.max_virtual_slots = max_virtual_slots
        self._debug_center_readout_printed = False
        if max_triangles is not None:
            k_t = max_triangles
        self.k_p = k_p
        self.k_t = k_t
        self.num_rbf = num_rbf
        self.rbf = GaussianRBF(num_rbf=num_rbf, cutoff=distance_cutoff)
        pair_geometry_features = num_rbf
        triangle_geometry_features = 3 * num_rbf + 4

        self.residue_input = nn.Linear(input_features, hidden_features)
        self.virtual_input = nn.Linear(input_features, hidden_features)
        if self.use_virtual_slot_embedding:
            self.virtual_slot_embedding = nn.Embedding(
                max_virtual_slots,
                hidden_features,
            )
            nn.init.normal_(self.virtual_slot_embedding.weight, mean=0.0, std=0.02)
        # Pair geometry is excluded from the initial pair embedding and retained
        # as static invariant conditioning for pair updates.
        self.pair_input = _mlp(
            2 * hidden_features,
            hidden_features,
            hidden_features,
            act,
            dropout,
        )

        def make_layer() -> SparseTriangleLayer:
            return SparseTriangleLayer(
                hidden_features=hidden_features,
                pair_geometry_features=pair_geometry_features,
                triangle_geometry_features=triangle_geometry_features,
                num_rbf=num_rbf,
                act=act,
                dropout=dropout,
                triangle_chunk_size=triangle_chunk_size,
            )

        self.num_layers = num_layers
        self.weight_share = weight_share
        if weight_share:
            self.shared_layer = make_layer()
        else:
            self.layers = nn.ModuleList([make_layer() for _ in range(num_layers)])

        self.readout = _mlp(
            2 * hidden_features, hidden_features, hidden_features, act, dropout
        )
        self.segmentation_head = _mlp(hidden_features, hidden_features, 1, act, dropout)
        self.center_attention = _mlp(
            2 * hidden_features + num_rbf,
            hidden_features,
            1,
            act,
            dropout,
        )
        self.center_offset_head = _mlp(
            2 * hidden_features + num_rbf,
            hidden_features,
            1,
            act,
            dropout,
        )
        if self.center_offset_init_zero:
            nn.init.zeros_(self.center_offset_head[-1].weight)
            nn.init.zeros_(self.center_offset_head[-1].bias)
        self.center_context_update = _mlp(
            2 * hidden_features,
            hidden_features,
            hidden_features,
            act,
            dropout,
        )
        self.center_context_norm = nn.LayerNorm(hidden_features)
        self.confidence_head = _mlp(
             hidden_features, hidden_features, 1, act, dropout
        )

    #Build sparse pair set P (i connect spatial neighbors(dense graph construction cutoff)+reverse neighbor+self+k_p nearest neighbors)
    def _sparse_pair_set(
        self,
        edge_index_residue_residue: Tensor,
        pos_residue: Tensor,
        num_nodes: int,
        residue_graph_id: Tensor,
    ) -> tuple[Tensor, Tensor]:
        self_nodes = torch.arange(num_nodes, device=edge_index_residue_residue.device)
        src_parts = [
            edge_index_residue_residue[0],
            edge_index_residue_residue[1],
            self_nodes,
        ]

        dst_parts = [
            edge_index_residue_residue[1],
            edge_index_residue_residue[0],
            self_nodes,
        ]
        residue_graph_id = residue_graph_id.view(-1).long()
        if residue_graph_id.numel() != num_nodes:
            raise ValueError("residue_graph_id must have one entry per residue.")

        topk_src, topk_dst = self._distance_topk_pairs(pos_residue, residue_graph_id)
        if topk_src.numel() > 0:
            src_parts.append(topk_src)
            dst_parts.append(topk_dst)

        src = torch.cat(src_parts)
        dst = torch.cat(dst_parts)
        keys = torch.unique(src * num_nodes + dst, sorted=True)
        return (
            torch.div(keys, num_nodes, rounding_mode="floor"),
            keys % num_nodes,
        )

    def _distance_topk_pairs(
        self, residue_pos: Tensor, residue_graph_id: Tensor
    ) -> tuple[Tensor, Tensor]:
        if self.k_p <= 0:
            empty = torch.empty(0, dtype=torch.long, device=residue_pos.device)
            return empty, empty

        src_parts = []
        dst_parts = []
        topology_pos = residue_pos.detach().float()
        residue_indices = torch.arange(residue_pos.shape[0], device=residue_pos.device)
        for graph_idx in residue_graph_id.unique(sorted=True):
            group = residue_indices[residue_graph_id == graph_idx]
            if group.numel() <= 1:
                continue

            group_pos = topology_pos[group]
            distances = torch.cdist(group_pos, group_pos)
            distances.fill_diagonal_(float("inf"))
            k = min(self.k_p, group.numel() - 1)
            nearest = torch.topk(distances, k=k, largest=False).indices

            src_parts.append(group.repeat_interleave(k))
            dst_parts.append(group[nearest.reshape(-1)])

        if not src_parts:
            empty = torch.empty(0, dtype=torch.long, device=residue_pos.device)
            return empty, empty
        return torch.cat(src_parts), torch.cat(dst_parts)
    #g_ij
    def _pair_geometry(
        self,
        pair_src: Tensor,
        pair_dst: Tensor,
        pos_residue: Tensor,
    ) -> Tensor:
        distances = (pos_residue[pair_src] - pos_residue[pair_dst]).norm(dim=-1)
        return self.rbf(distances)
    

    def _triangle_index(
        self,
        pair_src: Tensor,
        pair_dst: Tensor,
        pos_residue: Tensor,
        residue_graph_id: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Build exactly the same valid sparse triangles without scanning all N nodes.

        For each central pair (i, j), candidate k values are only the outgoing
        sparse neighbors of i. A candidate is retained iff (k, j) also exists,
        it is non-degenerate and in the same protein, and its point-to-segment
        distance is within ``triangle_cutoff``. The closest ``k_t`` candidates
        are returned, matching the original definition.

        Because ``pair_src/pair_dst`` are sorted by the key i*N+j, outgoing
        neighbors form CSR rows and (k,j) can be found by ``searchsorted``. The
        construction cost is approximately O(|P| * average_degree), rather than
        O(|P| * N).
        """
        device = pair_src.device
        num_nodes = pos_residue.shape[0]
        num_pairs = pair_src.numel()

        if num_pairs == 0 or self.k_t <= 0 or num_nodes == 0:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty, empty

        with torch.no_grad():
            pos = pos_residue.detach().float()

            # pair keys are sorted because _sparse_pair_set uses sorted unique.
            pair_keys = pair_src * num_nodes + pair_dst
            row_counts = torch.bincount(pair_src, minlength=num_nodes)
            row_ptr = torch.empty(num_nodes + 1, dtype=torch.long, device=device)
            row_ptr[0] = 0
            torch.cumsum(row_counts, dim=0, out=row_ptr[1:])

            max_degree = int(row_counts.max().item())
            if max_degree == 0:
                empty = torch.empty(0, dtype=torch.long, device=device)
                return empty, empty, empty

            neighbor_offsets = torch.arange(
                max_degree, dtype=torch.long, device=device
            )
            chunk_size = max(1, int(self.triangle_index_chunk_size))
            k_top = min(int(self.k_t), max_degree)

            out_pair_ik: list[Tensor] = []
            out_pair_kj: list[Tensor] = []
            out_pair_ij: list[Tensor] = []

            for start in range(0, num_pairs, chunk_size):
                end = min(start + chunk_size, num_pairs)
                i = pair_src[start:end]
                j = pair_dst[start:end]
                degree = row_counts[i]

                # Padded CSR row lookup: candidate pair IDs for every (i, k).
                ik = row_ptr[i].unsqueeze(1) + neighbor_offsets.unsqueeze(0)
                valid_ik = neighbor_offsets.unsqueeze(0) < degree.unsqueeze(1)
                ik_safe = ik.clamp(max=num_pairs - 1)
                k = pair_dst[ik_safe]

                # Exact lookup of (k, j) in the sorted sparse-pair keys.
                kj_key = k * num_nodes + j.unsqueeze(1)
                kj_pos = torch.searchsorted(pair_keys, kj_key)
                kj_safe = kj_pos.clamp(max=num_pairs - 1)
                has_kj = (kj_pos < num_pairs) & (pair_keys[kj_safe] == kj_key)

                valid = (
                    valid_ik
                    & has_kj
                    & (k != i.unsqueeze(1))
                    & (k != j.unsqueeze(1))
                    & (residue_graph_id[k] == residue_graph_id[i].unsqueeze(1))
                )

                xi = pos[i]
                xj = pos[j]
                xk = pos[k]
                segment = xj - xi
                offset = xk - xi.unsqueeze(1)
                denom = (segment * segment).sum(dim=-1).clamp_min(1e-12)
                t = (offset * segment.unsqueeze(1)).sum(dim=-1) / denom.unsqueeze(1)
                t.clamp_(0.0, 1.0)
                closest = xi.unsqueeze(1) + t.unsqueeze(-1) * segment.unsqueeze(1)
                distance = (xk - closest).norm(dim=-1)

                scores = distance.masked_fill(
                    ~(valid & (distance <= float(self.triangle_cutoff))),
                    float("inf"),
                )
                top_dist, top_column = torch.topk(
                    scores,
                    k=k_top,
                    dim=1,
                    largest=False,
                    sorted=True,
                )
                top_valid = torch.isfinite(top_dist)
                selected_ik = ik_safe.gather(1, top_column)
                selected_kj = kj_safe.gather(1, top_column)
                central_ids = torch.arange(
                    start, end, dtype=torch.long, device=device
                ).unsqueeze(1).expand(-1, k_top)

                out_pair_ik.append(selected_ik[top_valid])
                out_pair_kj.append(selected_kj[top_valid])
                out_pair_ij.append(central_ids[top_valid])

            triangle_pair_ik = torch.cat(out_pair_ik, dim=0)
            triangle_pair_kj = torch.cat(out_pair_kj, dim=0)
            triangle_pair_ij = torch.cat(out_pair_ij, dim=0)
            if triangle_pair_ij.numel() == 0:
                empty = torch.empty(0, dtype=torch.long, device=device)
                return empty, empty, empty
            return triangle_pair_ik, triangle_pair_kj, triangle_pair_ij

    def _triangle_geometry(
        self,
        pair_src: Tensor,
        pair_dst: Tensor,
        pair_ik: Tensor,
        pair_kj: Tensor,
        pair_ij: Tensor,
        residue_pos: Tensor,
    ) -> Tensor:
        if pair_ij.numel() == 0:
            return residue_pos.new_zeros((0, 3 * self.num_rbf + 4))
        i = pair_src[pair_ij]
        j = pair_dst[pair_ij]
        k = pair_dst[pair_ik]
        xi, xj, xk = residue_pos[i], residue_pos[j], residue_pos[k]
        d_ij = (xi - xj).norm(dim=-1)
        d_ik = (xi - xk).norm(dim=-1)
        d_kj = (xk - xj).norm(dim=-1)
        cos_k = self._cosine(xi - xk, xj - xk)
        cos_i = self._cosine(xk - xi, xj - xi)
        cos_j = self._cosine(xi - xj, xk - xj)
        valid = (
            ((pair_ik >= 0) & (pair_kj >= 0))
            .to(residue_pos.dtype)
            .unsqueeze(-1)
        )
        return torch.cat(
            [
                self.rbf(d_ij),
                self.rbf(d_ik),
                self.rbf(d_kj),
                cos_k,
                cos_i,
                cos_j,
                valid,
            ],
            dim=-1,
        )

    @staticmethod
    def _cosine(a: Tensor, b: Tensor) -> Tensor:
        return (
            (a * b).sum(dim=-1)
            / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-8)
        ).unsqueeze(-1)

    def _debug_center_readout(
        self,
        center_alpha: Tensor,
        seg_prob: Tensor,
        pred_pos_virtual: Tensor,
        pos_virtual: Tensor,
        virtual_idx: Tensor,
    ) -> None:
        with torch.no_grad():
            entropy_terms = -center_alpha * torch.log(center_alpha.clamp_min(1e-8))
            entropy = center_alpha.new_zeros(pos_virtual.shape[0])
            entropy.index_add_(0, virtual_idx, entropy_terms)
            print(
                "Sparse2FWL center_readout "
                f"alpha[min/max/mean]="
                f"{center_alpha.min().item():.4g}/"
                f"{center_alpha.max().item():.4g}/"
                f"{center_alpha.mean().item():.4g} "
                f"seg[min/max/mean]="
                f"{seg_prob.min().item():.4g}/"
                f"{seg_prob.max().item():.4g}/"
                f"{seg_prob.mean().item():.4g} "
                f"pred_pos[mean/std]="
                f"{pred_pos_virtual.mean().item():.4g}/"
                f"{pred_pos_virtual.std().item():.4g} "
                f"init_pos[mean/std]="
                f"{pos_virtual.mean().item():.4g}/"
                f"{pos_virtual.std().item():.4g} "
                f"entropy_mean={entropy.mean().item():.4g}"
            )
            self._debug_center_readout_printed = True

    def forward(
        self,
        x_residue: Tensor,
        pos_residue: Tensor,
        x_virtual: Tensor,
        pos_virtual: Tensor,
        edge_index_residue_residue: Tensor,
        edge_index_residue_virtual: Tensor,
        edge_index_virtual_residue: Tensor,
        residue_graph_id: Tensor,
        virtual_slot_ids: Tensor,
        return_core_features: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor] | Sparse2FWLCoreFeatures:
        assert pos_residue.shape[-1] == 3
        assert pos_virtual.shape[-1] == 3
        assert x_residue.shape[0] == pos_residue.shape[0]
        assert x_virtual.shape[0] == pos_virtual.shape[0]
        residue_idx, virtual_idx = edge_index_residue_virtual
        if (
            edge_index_virtual_residue.shape != edge_index_residue_virtual.shape
            or not torch.equal(
                edge_index_virtual_residue, edge_index_residue_virtual.flip(0)
            )
        ):
            raise ValueError("Forward and reverse residue-virtual edges must agree.")
        residue_degree = torch.bincount(residue_idx, minlength=x_residue.shape[0])
        virtual_degree = torch.bincount(virtual_idx, minlength=x_virtual.shape[0])
        if torch.any(residue_degree == 0) or torch.any(virtual_degree == 0):
            raise ValueError("Every residue and virtual node must participate in an edge.")
        residue_graph_id = residue_graph_id.view(-1).long()
        virtual_slot_ids = virtual_slot_ids.view(-1).long()
        if residue_graph_id.numel() != x_residue.shape[0]:
            raise ValueError("residue_graph_id must have one entry per residue.")
        if virtual_slot_ids.numel() != x_virtual.shape[0]:
            raise ValueError("virtual_slot_ids must have one entry per virtual node.")
        rr_src, rr_dst = edge_index_residue_residue
        if not torch.equal(residue_graph_id[rr_src], residue_graph_id[rr_dst]):
            raise ValueError("A residue-residue edge crosses graph boundaries.")
        residue_features = self.residue_input(x_residue)
        virtual_features = self.virtual_input(x_virtual)
        if self.use_virtual_slot_embedding:
            if torch.any(virtual_slot_ids >= self.max_virtual_slots) or torch.any(
                virtual_slot_ids < 0
            ):
                raise ValueError("virtual_slot_ids exceed the configured embedding table.")
            virtual_features = virtual_features + self.virtual_slot_embedding(
                virtual_slot_ids
            )
        initial_virtual_pos = pos_virtual

        pair_src, pair_dst = self._sparse_pair_set(
            edge_index_residue_residue,
            pos_residue,
            num_nodes=x_residue.shape[0],
            residue_graph_id=residue_graph_id,
        )
        pair_counts = torch.bincount(
            pair_src, minlength=x_residue.shape[0]
        ).clamp_min(1)
        pair_inverse_counts = (
            pair_counts.to(dtype=residue_features.dtype).reciprocal().unsqueeze(-1)
        )

        # Fixed virtual coordinates make this edge geometry invariant across all
        # layers and identical to the geometry used by the final center readout.
        virtual_distance = (
            pos_residue[residue_idx] - initial_virtual_pos[virtual_idx]
        ).norm(dim=-1)
        virtual_edge_rbf = self.rbf(virtual_distance)
        #g_ij
        pair_geometry = self._pair_geometry(
            pair_src,
            pair_dst,
            pos_residue,
        )
        #init H_ij
        pair_features = self.pair_input(
            torch.cat(
                [residue_features[pair_src], residue_features[pair_dst]],
                dim=-1,
            )
        )
        # Build sparse triangle indices; tau_ijk carries triangle geometry.
        triangle_pair_ik, triangle_pair_kj, triangle_pair_ij = self._triangle_index(
            pair_src, pair_dst, pos_residue, residue_graph_id
        )
        #\tau_ijk
        triangle_geometry = self._triangle_geometry(
            pair_src,
            pair_dst,
            triangle_pair_ik,
            triangle_pair_kj,
            triangle_pair_ij,
            pos_residue,
        )
        #Run num_layers sparse triangle layers.
        for layer_idx in range(self.num_layers):
            layer = self.shared_layer if self.weight_share else self.layers[layer_idx]
            residue_features, pair_features, virtual_features = layer(
                residue_features=residue_features,
                pair_features=pair_features,
                pair_geometry=pair_geometry,
                pair_src=pair_src,
                pair_inverse_counts=pair_inverse_counts,
                triangle_pair_ik=triangle_pair_ik,
                triangle_pair_kj=triangle_pair_kj,
                triangle_pair_ij=triangle_pair_ij,
                triangle_geometry=triangle_geometry,
                virtual_features=virtual_features,
                residue_idx=residue_idx,
                virtual_idx=virtual_idx,
                virtual_edge_rbf=virtual_edge_rbf,
            )

        pair_context = _index_mean(
            pair_features,
            pair_src,
            dim_size=x_residue.shape[0],
            inverse_counts=pair_inverse_counts,
        )
        residue_readout = self.readout(
            torch.cat([residue_features, pair_context], dim=-1)
        )
        segmentation_logits = self.segmentation_head(residue_readout)

        if return_core_features:
            return Sparse2FWLCoreFeatures(
                segmentation_logits=segmentation_logits,
                residue_features=residue_features,
                pair_context=pair_context,
                virtual_features=virtual_features,
                residue_idx=residue_idx,
                virtual_idx=virtual_idx,
                distance_rbf=virtual_edge_rbf,
            )

        # Virtual positions are fixed, so initial/current anchors are identical.
        # Reuse the RBF already computed for virtual message passing.
        distance_rbf = virtual_edge_rbf
        center_attention_input = torch.cat(
            [
                virtual_features[virtual_idx],
                residue_features[residue_idx],
                distance_rbf,
            ],
            dim=-1,
        )
        center_logits = self.center_attention(center_attention_input).squeeze(-1)

        seg_prob = torch.sigmoid(segmentation_logits).squeeze(-1)
        seg_prob_for_center = seg_prob.detach() if self.center_seg_detach else seg_prob
        center_logits = center_logits + self.center_seg_guidance_weight * torch.log(
            seg_prob_for_center[residue_idx].clamp_min(1e-6)
        )
        center_alpha = softmax(
            center_logits,
            virtual_idx,
            num_nodes=virtual_features.shape[0],
        )

        center_base = pos_virtual.new_zeros(pos_virtual.shape)
        center_base.index_add_(
            0,
            virtual_idx,
            (pos_residue[residue_idx] * center_alpha.unsqueeze(-1)).to(
                dtype=center_base.dtype
            ),
        )
        if self.use_center_offset:
            offset_scalar = torch.tanh(
                self.center_offset_head(center_attention_input)
            )
            relative_to_center = pos_residue[residue_idx] - center_base[virtual_idx]
            center_offset = center_base.new_zeros(center_base.shape)
            center_offset.index_add_(
                0,
                virtual_idx,
                (
                    relative_to_center
                    * center_alpha.unsqueeze(-1)
                    * offset_scalar
                ).to(dtype=center_offset.dtype),
            )
            offset_norm = center_offset.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            center_offset = center_offset * (
                self.max_center_offset / offset_norm
            ).clamp(max=1.0)
            pred_pos_virtual = center_base + center_offset
        else:
            pred_pos_virtual = center_base

        center_context = virtual_features.new_zeros(virtual_features.shape)
        center_context.index_add_(
            0,
            virtual_idx,
            residue_features[residue_idx].to(dtype=center_context.dtype)
            * center_alpha.to(dtype=center_context.dtype).unsqueeze(-1),
        )
        virtual_features_for_conf = self.center_context_norm(
            virtual_features
            + self.center_context_update(
                torch.cat([virtual_features, center_context], dim=-1)
            )
        )
        # Return raw confidence values; BindingSitesLoss/ConfidenceLoss applies
        # the appropriate objective and must not receive a sigmoid here.
        confidence = self.confidence_head(virtual_features_for_conf)

        if self.debug_center_readout and not self._debug_center_readout_printed:
            self._debug_center_readout(
                center_alpha,
                seg_prob,
                pred_pos_virtual,
                pos_virtual,
                virtual_idx,
            )

        return (
            segmentation_logits,
            pred_pos_virtual,
            virtual_features_for_conf,
            confidence,
        )
