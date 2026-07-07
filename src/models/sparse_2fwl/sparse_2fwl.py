import math
from typing import Callable

import torch
from torch import Tensor, nn
from torch_geometric.utils import softmax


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


def _index_mean(x: Tensor, index: Tensor, dim_size: int) -> Tensor:
    out = x.new_zeros(dim_size, x.shape[-1])
    out.index_add_(0, index, x)
    counts = x.new_zeros(dim_size, 1)
    counts.index_add_(0, index, x.new_ones(index.numel(), 1))
    return out / counts.clamp_min(1.0)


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
        triangle_pair_ik: Tensor,
        triangle_pair_kj: Tensor,
        triangle_pair_ij: Tensor,
        triangle_geometry: Tensor,
        virtual_features: Tensor,
        residue_pos: Tensor,
        virtual_pos: Tensor,
        edge_index_residue_virtual: Tensor,
        virtual_rbf: GaussianRBF,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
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
                        pair_features[triangle_pair_ik[triangle_slice]],#H_ik
                        pair_features[triangle_pair_kj[triangle_slice]],#H_kj
                        pair_features[triangle_pair_ij[triangle_slice]],#H_ij
                        triangle_geometry[triangle_slice],#\tau_ijk
                    ],
                    dim=-1,
                )
                #triangle_message =T_ijk=MLP([H_ik, H_kj, H_ij, tau_ijk])
                triangle_messages = self.triangle_message(triangle_input)
                #weighted_triangle_message: \alpha_ijk * T_ijk
                weighted_triangle_messages = (
                    triangle_messages
                    * triangle_alpha[triangle_slice].unsqueeze(-1)
                ).to(pair_messages.dtype)
                #summation over k: M_ij = \sum_k \alpha_ijk * T_ijk
                pair_messages = pair_messages.index_add(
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
            pair_features, pair_src, dim_size=residue_features.shape[0]
        )
        #update h^{l+1}_i
        residue_features = self.residue_norm(
            residue_features
            + self.residue_update(torch.cat([residue_features, pair_context], dim=-1))
        )

        residue_idx, virtual_idx = edge_index_residue_virtual
        relative = residue_pos[residue_idx] - virtual_pos[virtual_idx]
        distance = relative.norm(dim=-1)
        virtual_input = torch.cat(
            [
                virtual_features[virtual_idx],
                residue_features[residue_idx],
                pair_context[residue_idx],
                virtual_rbf(distance),
            ],
            dim=-1,
        )
        virtual_messages = self.virtual_message(virtual_input)
        virtual_alpha = softmax(
            self.virtual_attention(virtual_input).squeeze(-1),
            virtual_idx,
            num_nodes=virtual_features.shape[0],
        )
        weighted_virtual_messages = (
            virtual_messages * virtual_alpha.unsqueeze(-1)
        ).to(virtual_features.dtype)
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
        return residue_features, pair_features, virtual_features, virtual_pos

    def _triangle_slices(self, num_triangles: int):
        chunk_size = max(1, self.triangle_chunk_size)
        for start in range(0, num_triangles, chunk_size):
            yield slice(start, min(start + chunk_size, num_triangles))


class Sparse2FWLVNEGNN(nn.Module):
    """Sparse higher-order equivariant virtual-node GNN for pocket prediction.

    Inputs are residue-level tensors: one node per protein residue, residue
    representative coordinates such as C-alpha coordinates, and precomputed
    spatial residue-residue edges. ``edge_index_residue_residue`` is expected to
    contain spatial pairs from preprocessing, for example C-alpha radius edges
    with an 8-12 Angstrom cutoff.

    The model adds self-pairs and per-protein distance TopK pairs to those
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

    @staticmethod
    #保证top-k sparse pair 只在同一个protein 内建立，不会跨batch 连接
    def _residue_graph_anchor(
        edge_index_residue_virtual: Tensor, num_nodes: int
    ) -> Tensor:
        residue_idx, virtual_idx = edge_index_residue_virtual
        sentinel = int(virtual_idx.max().item()) + 1
        anchor = torch.full(
            (num_nodes,), sentinel, dtype=torch.long, device=residue_idx.device
        )
        anchor.scatter_reduce_(
            0, residue_idx, virtual_idx, reduce="amin", include_self=True
        )
        return anchor

    def _virtual_slot_ids(
        self,
        edge_index_residue_virtual: Tensor,
        num_residues: int,
        num_virtuals: int,
    ) -> Tensor:
        if num_virtuals == 0:
            return torch.empty(
                0, dtype=torch.long, device=edge_index_residue_virtual.device
            )

        residue_idx, virtual_idx = edge_index_residue_virtual
        virtual_ids = torch.arange(
            num_virtuals,
            dtype=torch.long,
            device=edge_index_residue_virtual.device,
        )
        if virtual_idx.numel() == 0:
            return virtual_ids.clamp(max=self.max_virtual_slots - 1)

        residue_anchor = self._residue_graph_anchor(
            edge_index_residue_virtual,
            num_residues,
        )
        sentinel = int(virtual_idx.max().item()) + 1
        virtual_graph_anchor = torch.full(
            (num_virtuals,),
            sentinel,
            dtype=torch.long,
            device=virtual_idx.device,
        )
        virtual_graph_anchor.scatter_reduce_(
            0,
            virtual_idx,
            residue_anchor[residue_idx],
            reduce="amin",
            include_self=True,
        )
        return (virtual_ids - virtual_graph_anchor).clamp(
            min=0,
            max=self.max_virtual_slots - 1,
        )

    #Build sparse pair set P (i connect spatial neighbors(dense graph construction cutoff)+reverse neighbor+self+k_p nearest neighbors)
    def _sparse_pair_set(
        self,
        edge_index_residue_residue: Tensor,
        edge_index_residue_virtual: Tensor,
        pos_residue: Tensor,
        num_nodes: int,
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
        anchor = self._residue_graph_anchor(edge_index_residue_virtual, num_nodes)

        topk_src, topk_dst = self._distance_topk_pairs(pos_residue, anchor)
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
        self, residue_pos: Tensor, residue_anchor: Tensor
    ) -> tuple[Tensor, Tensor]:
        if self.k_p <= 0:
            empty = torch.empty(0, dtype=torch.long, device=residue_pos.device)
            return empty, empty

        src_parts = []
        dst_parts = []
        topology_pos = residue_pos.detach().float()
        residue_indices = torch.arange(residue_pos.shape[0], device=residue_pos.device)
        for anchor in residue_anchor.unique(sorted=True):
            group = residue_indices[residue_anchor == anchor]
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
        residue_anchor: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Implementation of sparse triangle construction.

        For each sparse pair (i, j), this finds valid intermediate residues k such that:

            (i, k) in P,
            (k, j) in P,
            k is in the same protein graph as i and j,
            k != i and k != j,
            distance(k, segment(i, j)) <= triangle_cutoff.

        Then it keeps the closest self.k_t residues k for each pair (i, j).

        Returns:
            triangle_pair_ik: pair index of (i, k)
            triangle_pair_kj: pair index of (k, j)
            triangle_pair_ij: pair index of (i, j)
        """

        device = pair_src.device
        num_nodes = pos_residue.shape[0]
        num_pairs = pair_src.numel()

        if num_pairs == 0 or self.k_t <= 0 or num_nodes == 0:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty, empty

        # Topology construction is discrete, so we should not build autograd graph here.
        with torch.no_grad():
            pos = pos_residue.detach().float()

            # ------------------------------------------------------------------
            # Dense GPU pair lookup:
            # pair_id[i, j] = index of sparse pair (i, j), or -1 if absent.
            #
            # For protein-scale residue graphs this is usually much faster than
            # Python dict lookup. Memory cost is O(N^2).
            # Example: N=1000 -> 1e6 int64 -> about 8 MB.
            # ------------------------------------------------------------------
            pair_id = torch.full(
                (num_nodes, num_nodes),
                -1,
                dtype=torch.long,
                device=device,
            )
            pair_id[pair_src, pair_dst] = torch.arange(
                num_pairs,
                dtype=torch.long,
                device=device,
            )

            all_nodes = torch.arange(num_nodes, dtype=torch.long, device=device)

            out_pair_ik = []
            out_pair_kj = []
            out_pair_ij = []

            chunk_size = max(1, int(self.triangle_index_chunk_size))
            k_top = min(int(self.k_t), num_nodes)

            for start in range(0, num_pairs, chunk_size):
                end = min(start + chunk_size, num_pairs)

                # Central pairs (i, j) in this chunk
                i = pair_src[start:end]  # [C]
                j = pair_dst[start:end]  # [C]
                c = i.numel()

                # --------------------------------------------------------------
                # Candidate pair lookup for all possible k:
                #
                # pair_ik[row, k] = pair id of (i_row, k), or -1
                # pair_kj[row, k] = pair id of (k, j_row), or -1
                # --------------------------------------------------------------
                pair_ik = pair_id[i.view(-1, 1), all_nodes.view(1, -1)]      # [C, N]
                pair_kj = pair_id[all_nodes.view(1, -1), j.view(-1, 1)]      # [C, N]

                # Same-protein constraint
                same_graph = (
                    residue_anchor[all_nodes].view(1, -1)
                    == residue_anchor[i].view(-1, 1)
                )

                # Non-degenerate triangle constraint
                not_i = all_nodes.view(1, -1) != i.view(-1, 1)
                not_j = all_nodes.view(1, -1) != j.view(-1, 1)

                # Require both sparse pairs: (i, k) and (k, j)
                valid = (
                    same_graph
                    & not_i
                    & not_j
                    & (pair_ik >= 0)
                    & (pair_kj >= 0)
                )

                # --------------------------------------------------------------
                # GPU point-to-segment distance:
                #
                # distance from x_k to segment(x_i, x_j)
                # --------------------------------------------------------------
                xi = pos[i]  # [C, 3]
                xj = pos[j]  # [C, 3]
                xk = pos[all_nodes]  # [N, 3]

                segment = xj - xi  # [C, 3]
                offset = xk.view(1, num_nodes, 3) - xi.view(c, 1, 3)  # [C, N, 3]

                denom = (segment * segment).sum(dim=-1).clamp_min(1e-12)  # [C]
                t = (offset * segment.view(c, 1, 3)).sum(dim=-1) / denom.view(c, 1)
                t = t.clamp(0.0, 1.0)

                closest = xi.view(c, 1, 3) + t.unsqueeze(-1) * segment.view(c, 1, 3)
                distance = (xk.view(1, num_nodes, 3) - closest).norm(dim=-1)  # [C, N]

                valid = valid & (distance <= float(self.triangle_cutoff))

                # Mask invalid candidates with +inf, then top-k closest k per pair.
                scores = distance.masked_fill(~valid, float("inf"))

                top_dist, top_node_pos = torch.topk(
                    scores,
                    k=k_top,
                    dim=1,
                    largest=False,
                    sorted=True,
                )

                top_valid = torch.isfinite(top_dist)

                if not top_valid.any():
                    continue

                top_pair_ik = pair_ik.gather(1, top_node_pos)
                top_pair_kj = pair_kj.gather(1, top_node_pos)

                central_pair_ids = torch.arange(
                    start,
                    end,
                    dtype=torch.long,
                    device=device,
                ).view(-1, 1).expand(-1, k_top)

                out_pair_ik.append(top_pair_ik[top_valid])
                out_pair_kj.append(top_pair_kj[top_valid])
                out_pair_ij.append(central_pair_ids[top_valid])

            if len(out_pair_ij) == 0:
                empty = torch.empty(0, dtype=torch.long, device=device)
                return empty, empty, empty

            triangle_pair_ik = torch.cat(out_pair_ik, dim=0)
            triangle_pair_kj = torch.cat(out_pair_kj, dim=0)
            triangle_pair_ij = torch.cat(out_pair_ij, dim=0)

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
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        assert pos_residue.shape[-1] == 3
        assert pos_virtual.shape[-1] == 3
        assert x_residue.shape[0] == pos_residue.shape[0]
        assert x_virtual.shape[0] == pos_virtual.shape[0]
        residue_features = self.residue_input(x_residue)
        virtual_features = self.virtual_input(x_virtual)
        if self.use_virtual_slot_embedding:
            slot_ids = self._virtual_slot_ids(
                edge_index_residue_virtual=edge_index_residue_virtual,
                num_residues=x_residue.shape[0],
                num_virtuals=x_virtual.shape[0],
            )
            assert slot_ids.shape[0] == x_virtual.shape[0]
            if slot_ids.numel() > 0:
                assert slot_ids.min().item() >= 0
                assert slot_ids.max().item() < self.max_virtual_slots
            virtual_features = virtual_features + self.virtual_slot_embedding(slot_ids)
        initial_virtual_pos = pos_virtual

        residue_anchor = self._residue_graph_anchor(
            edge_index_residue_virtual, x_residue.shape[0]
        )
        pair_src, pair_dst = self._sparse_pair_set(
            edge_index_residue_residue,
            edge_index_residue_virtual,
            pos_residue,
            num_nodes=x_residue.shape[0],
        )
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
        triangle_pair_ik, triangle_pair_kj, triangle_pair_ij = self._triangle_index(
            pair_src, pair_dst, pos_residue, residue_anchor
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
            residue_features, pair_features, virtual_features, pos_virtual = layer(
                residue_features=residue_features,
                pair_features=pair_features,
                pair_geometry=pair_geometry,
                pair_src=pair_src,
                triangle_pair_ik=triangle_pair_ik,
                triangle_pair_kj=triangle_pair_kj,
                triangle_pair_ij=triangle_pair_ij,
                triangle_geometry=triangle_geometry,
                virtual_features=virtual_features,
                residue_pos=pos_residue,
                virtual_pos=pos_virtual,
                edge_index_residue_virtual=edge_index_residue_virtual,
                virtual_rbf=self.rbf,
            )

        pair_context = _index_mean(pair_features, pair_src, dim_size=x_residue.shape[0])
        residue_readout = self.readout(
            torch.cat([residue_features, pair_context], dim=-1)
        )
        segmentation_logits = self.segmentation_head(residue_readout)

        residue_idx, virtual_idx = edge_index_residue_virtual
        anchor_pos = (
            initial_virtual_pos if self.center_use_initial_virtual_pos else pos_virtual
        )
        relative = pos_residue[residue_idx] - anchor_pos[virtual_idx]
        distance = relative.norm(dim=-1)
        distance_rbf = self.rbf(distance)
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
                center_base.dtype
            ),
        )
        if self.use_center_offset:
            center_offset_input = torch.cat(
                [
                    virtual_features[virtual_idx],
                    residue_features[residue_idx],
                    distance_rbf,
                ],
                dim=-1,
            )
            offset_scalar = torch.tanh(self.center_offset_head(center_offset_input))
            relative_to_center = pos_residue[residue_idx] - center_base[virtual_idx]
            center_offset = center_base.new_zeros(center_base.shape)
            center_offset.index_add_(
                0,
                virtual_idx,
                (
                    relative_to_center
                    * center_alpha.unsqueeze(-1)
                    * offset_scalar
                ).to(center_offset.dtype),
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
            (residue_features[residue_idx] * center_alpha.unsqueeze(-1)).to(
                center_context.dtype
            ),
        )
        virtual_features_for_conf = self.center_context_norm(
            virtual_features
            + self.center_context_update(
                torch.cat([virtual_features, center_context], dim=-1)
            )
        )
        confidence = self.confidence_head(virtual_features_for_conf
        )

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
