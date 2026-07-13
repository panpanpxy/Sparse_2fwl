from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import nn

from src.datasets.binding_dataset import (
    CoarseBindingDataModule,
    FineBindingDataModule,
)
from src.datasets.utils import (
    GraphInfo,
    ResidueGraphInfo,
    create_hetero_graph,
    create_residue_only_graph,
)
from src.models.coarse_to_fine.coarse_to_fine import CoarseToFineSparse2FWL
from src.models.coarse_to_fine.fine_sparse_2fwl import FineSparse2FWLRefiner
from src.models.sparse_2fwl import (
    Sparse2FWLCore,
    Sparse2FWLPocketPredictor,
    Sparse2FWLVNEGNN,
)


def _graph_inputs(num_residues: int = 4):
    coords = np.arange(num_residues * 3, dtype=np.float32).reshape(num_residues, 3)
    coords[:, 1:] = 0.0
    return dict(
        protein_name="toy",
        coords=coords,
        ligand_coords=np.zeros((1, 3), dtype=np.float32),
        ligand_ids=np.zeros(1, dtype=np.int64),
        res_names=np.array(["ALA"] * num_residues),
        binding_sites=np.zeros((1, 3), dtype=np.float32),
        binding_residues=np.array([1, 0, 0, 1], dtype=np.float32)[:num_residues],
        res_depths=np.ones(num_residues, dtype=np.float32),
        esm_features=np.ones((num_residues, 3), dtype=np.float32),
    )


def test_coarse_and_fine_raw_graphs_are_residue_only():
    for variant in ("coarse", "fine"):
        graph = create_residue_only_graph(
            **_graph_inputs(),
            graph_info=ResidueGraphInfo(max_neighbours=24, neigh_dist_cutoff=3.1),
        )
        assert "atom" in graph.node_types
        assert "global_node" not in graph.node_types, variant
        assert ("atom", "to", "global_node") not in graph.edge_types
        assert ("global_node", "to", "atom") not in graph.edge_types
        assert graph["atom", "to", "atom"].edge_index.numel() > 0
        assert graph["atom"].original_residue_id.tolist() == [0, 1, 2, 3]


def _small_backbone(
    input_features: int,
    expected_virtuals: int | None = None,
    fine: bool = False,
):
    entry = FineSparse2FWLRefiner if fine else Sparse2FWLPocketPredictor
    return entry(
        input_features=input_features,
        hidden_features=16,
        num_layers=1,
        act=nn.SiLU,
        dropout=0.0,
        num_rbf=4,
        distance_cutoff=20.0,
        triangle_cutoff=20.0,
        k_p=2,
        k_t=2,
        expected_virtual_nodes_per_graph=expected_virtuals,
    )


def test_fine_independent_crops_overlap_fallback_and_backward():
    residue_x = torch.randn(6, 4, requires_grad=True)
    residue_pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [11.0, 0.0, 0.0],
            [12.0, 0.0, 0.0],
        ]
    )
    residue_batch = torch.tensor([0, 0, 0, 1, 1, 1])
    residue_edges = torch.tensor(
        [[0, 1, 1, 2, 3, 4, 4, 5], [1, 0, 2, 1, 4, 3, 5, 4]]
    )
    anchors = torch.tensor(
        [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [10.5, 0.0, 0.0], [100.0, 0.0, 0.0]]
    )
    anchor_batch = torch.tensor([0, 0, 1, 1])
    model = CoarseToFineSparse2FWL(
        backbone=_small_backbone(4, fine=True), top_k=2, crop_radius=1.1
    )

    with np.testing.assert_warns(RuntimeWarning):
        out = model(
            residue_x,
            residue_pos,
            residue_batch,
            residue_edges,
            anchors,
            anchor_batch,
            init_center_scores=torch.zeros(4),
        )

    torch.testing.assert_close(out["pos_virtual"], anchors)
    assert out["pos_virtual"].shape[0] == anchors.shape[0]
    assert out["candidate_slot_id"].tolist() == [0, 1, 0, 1]
    assert out["empty_crop_fallback"].tolist() == [False, False, False, True]
    assert out["edge_index_residue_virtual"].shape[1] == out["x_residue"].shape[0]
    assert torch.equal(
        out["edge_index_residue_virtual"][1], out["local_to_candidate"]
    )
    assert len(set(out["local_to_global_residue"].tolist())) < out[
        "local_to_global_residue"
    ].numel()
    rr = out["edge_index_residue_residue"]
    assert torch.equal(out["local_to_candidate"][rr[0]], out["local_to_candidate"][rr[1]])
    nonfallback = ~out["empty_crop_fallback"][out["local_to_candidate"]]
    distances = torch.norm(
        out["pos_residue"] - anchors[out["local_to_candidate"]], dim=-1
    )
    assert torch.all(distances[nonfallback] <= 1.1)
    loss = sum(
        value.square().mean()
        for value in (
            out["segmentation_logits"],
            out["pred_centers"],
            out["virtual_features"],
            out["confidence_logits"],
        )
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert residue_x.grad is not None and torch.isfinite(residue_x.grad).all()


def test_standalone_fibonacci_complete_bipartite_batch_grouping():
    residues_per_graph = 3
    virtuals_per_graph = 8
    residue_batch = torch.arange(2).repeat_interleave(residues_per_graph)
    virtual_batch = torch.arange(2).repeat_interleave(virtuals_per_graph)
    rv_parts = []
    for graph_idx in range(2):
        residues = torch.arange(residues_per_graph) + graph_idx * residues_per_graph
        virtuals = torch.arange(virtuals_per_graph) + graph_idx * virtuals_per_graph
        rv_parts.append(
            torch.stack(
                [
                    residues.repeat(virtuals_per_graph),
                    virtuals.repeat_interleave(residues_per_graph),
                ]
            )
        )
    rv = torch.cat(rv_parts, dim=1)
    assert rv.shape[1] == 2 * residues_per_graph * virtuals_per_graph
    assert torch.all(torch.bincount(rv[0], minlength=6) == virtuals_per_graph)
    assert torch.all(torch.bincount(rv[1], minlength=16) == residues_per_graph)
    assert torch.equal(residue_batch[rv[0]], virtual_batch[rv[1]])

    model = _small_backbone(4, expected_virtuals=8)
    slots = model._virtual_slot_ids(rv, 6, 16, virtual_batch=virtual_batch)
    assert slots.tolist() == list(range(8)) + list(range(8))
    empty_rr = torch.empty((2, 0), dtype=torch.long)
    pos = torch.randn(6, 3)
    pair_src, pair_dst = model._sparse_pair_set(
        empty_rr, rv, pos, 6, residue_batch=residue_batch
    )
    assert torch.equal(residue_batch[pair_src], residue_batch[pair_dst])
    outputs = model(
        torch.randn(6, 4),
        pos,
        torch.randn(16, 4),
        torch.randn(16, 3),
        empty_rr,
        rv,
        rv.flip(0),
        residue_batch=residue_batch,
        virtual_batch=virtual_batch,
    )
    assert all(torch.isfinite(value).all() for value in outputs)


def test_pure_and_fine_entries_share_one_core_type():
    pure = _small_backbone(4)
    fine = _small_backbone(4, fine=True)
    assert isinstance(pure.core, Sparse2FWLCore)
    assert isinstance(fine.core, Sparse2FWLCore)
    assert type(pure) is not type(fine)


def test_entry_models_load_legacy_unprefixed_core_keys():
    for fine in (False, True):
        source = _small_backbone(4, fine=fine)
        legacy_state = {
            key.removeprefix("core."): value.clone()
            for key, value in source.state_dict().items()
        }
        restored = _small_backbone(4, fine=fine)
        restored.load_state_dict(legacy_state, strict=True)
        for key, value in source.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value)


def test_fibonacci_graph_retains_complete_bipartite_edges():
    graph = create_hetero_graph(
        **_graph_inputs(),
        graph_info=GraphInfo(
            max_neighbours=24, number_of_global_nodes=8, neigh_dist_cutoff=3.1
        ),
    )
    n = graph["atom"].num_nodes
    rv = graph["atom", "to", "global_node"].edge_index
    vr = graph["global_node", "to", "atom"].edge_index
    assert rv.shape[1] == vr.shape[1] == 8 * n
    assert torch.all(torch.bincount(rv[0], minlength=n) == 8)
    assert torch.all(torch.bincount(rv[1], minlength=8) == n)


def test_new_hydra_targets_instantiate(tmp_path: Path):
    for filename, expected in (
        ("coarse_stage.yaml", CoarseBindingDataModule),
        ("fine_stage.yaml", FineBindingDataModule),
    ):
        cfg = OmegaConf.load(Path("configs/data") / filename)
        cfg.root = str(tmp_path)
        cfg.train_valid_split = "scpdb"
        assert isinstance(instantiate(cfg), expected)

    model_cfg = OmegaConf.load(
        "configs/model/coarse_to_fine/fine_sparse_2fwl.yaml"
    )
    model_cfg.backbone.input_features = 4
    model_cfg.backbone.hidden_features = 8
    model_cfg.backbone.num_layers = 1
    assert isinstance(instantiate(model_cfg), CoarseToFineSparse2FWL)
