import torch
from torch import nn

from src.models.sparse_2fwl import Sparse2FWLVNEGNN


def _inputs():
    x_residue = torch.randn(4, 8)
    pos_residue = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    x_virtual = torch.randn(2, 8)
    pos_virtual = torch.tensor([[0.5, 0.5, 0.5], [-0.5, -0.5, -0.5]])
    residue_edges = torch.tensor(
        [
            [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
            [1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2],
        ]
    )
    residue_virtual_edges = torch.tensor(
        [
            [0, 1, 2, 3, 0, 1, 2, 3],
            [0, 0, 0, 0, 1, 1, 1, 1],
        ]
    )
    return (
        x_residue,
        pos_residue,
        x_virtual,
        pos_virtual,
        residue_edges,
        residue_virtual_edges,
        residue_virtual_edges.flip(0),
    )


def test_forward_shapes_and_e3_equivariance():
    torch.manual_seed(7)
    model = Sparse2FWLVNEGNN(
        input_features=8,
        hidden_features=16,
        num_layers=2,
        act=nn.SiLU,
        dropout=0.0,
        num_rbf=8,
        distance_cutoff=4.0,
        k_p=2,
        k_t=4,
        triangle_chunk_size=3,
    ).eval()
    inputs = _inputs()
    logits, centers, virtual_features, confidence = model(*inputs)

    assert logits.shape == (4, 1)
    assert centers.shape == (2, 3)
    assert virtual_features.shape == (2, 16)
    assert confidence.shape == (2, 1)
    assert not any("coordinate_weight" in name for name, _ in model.named_modules())
    assert not any("virtual_to_residue" in name for name, _ in model.named_modules())
    assert not hasattr(model, "sequence_embedding")

    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    translation = torch.tensor([2.0, -3.0, 1.5])
    transformed = list(inputs)
    transformed[1] = inputs[1] @ rotation.T + translation
    transformed[3] = inputs[3] @ rotation.T + translation
    transformed_logits, transformed_centers, _, transformed_confidence = model(
        *transformed
    )

    torch.testing.assert_close(transformed_logits, logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        transformed_confidence, confidence, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        transformed_centers,
        centers @ rotation.T + translation,
        atol=1e-5,
        rtol=1e-5,
    )


def test_pair_geometry_is_distance_rbf_only():
    model = Sparse2FWLVNEGNN(
        input_features=8,
        hidden_features=16,
        num_layers=1,
        act=nn.SiLU,
        num_rbf=8,
        distance_cutoff=4.0,
        k_p=1,
        k_t=1,
    )
    pos_residue = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    )
    pair_src = torch.tensor([0, 1, 2])
    pair_dst = torch.tensor([1, 2, 0])

    pair_geometry = model._pair_geometry(pair_src, pair_dst, pos_residue)

    assert pair_geometry.shape == (3, 8)


def test_default_capacity_is_within_target_range():
    model = Sparse2FWLVNEGNN(
        input_features=1301,
        hidden_features=128,
        num_layers=2,
        act=nn.SiLU,
        dropout=0.1,
        num_rbf=16,
        distance_cutoff=2.4,
        triangle_cutoff=2.4,
        k_p=24,
        k_t=8,
        triangle_chunk_size=16384,
        weight_share=False,
    )
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    assert 1_200_000 <= trainable_parameters <= 1_700_000


def test_distance_topk_pairs_are_built_without_spatial_edges():
    model = Sparse2FWLVNEGNN(
        input_features=8,
        hidden_features=16,
        num_layers=1,
        act=nn.SiLU,
        k_p=1,
        k_t=1,
        num_rbf=4,
    )
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    )
    empty_edges = torch.empty(2, 0, dtype=torch.long)
    residue_virtual_edges = torch.tensor([[0, 1, 2], [0, 0, 0]])

    pair_src, pair_dst = model._sparse_pair_set(
        empty_edges,
        residue_virtual_edges,
        pos,
        num_nodes=3,
    )
    pairs = set(zip(pair_src.tolist(), pair_dst.tolist()))

    assert (0, 1) in pairs
    assert (1, 0) in pairs
    assert (2, 1) in pairs


def test_triangle_index_excludes_degenerate_intermediates():
    model = Sparse2FWLVNEGNN(
        input_features=8,
        hidden_features=16,
        num_layers=1,
        act=nn.SiLU,
        k_p=2,
        k_t=8,
        num_rbf=4,
        triangle_cutoff=10.0,
    )
    pair_src = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    pair_dst = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2])
    pos_residue = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]]
    )
    residue_anchor = torch.zeros(3, dtype=torch.long)

    pair_ik, _, pair_ij = model._triangle_index(
        pair_src, pair_dst, pos_residue, residue_anchor
    )
    i = pair_src[pair_ij]
    j = pair_dst[pair_ij]
    k = pair_dst[pair_ik]

    assert torch.all(k != i)
    assert torch.all(k != j)


def test_virtual_slot_ids_are_local_per_protein_graph():
    model = Sparse2FWLVNEGNN(
        input_features=8,
        hidden_features=16,
        num_layers=1,
        act=nn.SiLU,
        k_p=1,
        k_t=1,
        num_rbf=4,
        max_virtual_slots=8,
    )
    residue_virtual_edges = torch.tensor(
        [
            [0, 1, 0, 1, 2, 3, 2, 3],
            [0, 0, 1, 1, 2, 2, 3, 3],
        ]
    )

    slot_ids = model._virtual_slot_ids(
        edge_index_residue_virtual=residue_virtual_edges,
        num_residues=4,
        num_virtuals=4,
    )

    torch.testing.assert_close(slot_ids, torch.tensor([0, 1, 0, 1]))


def test_virtual_slot_embedding_can_be_disabled():
    model = Sparse2FWLVNEGNN(
        input_features=8,
        hidden_features=16,
        num_layers=1,
        act=nn.SiLU,
        k_p=1,
        k_t=1,
        num_rbf=4,
        use_virtual_slot_embedding=False,
    )

    assert not hasattr(model.core, "virtual_slot_embedding")


def test_mixed_precision_forward_and_backward():
    if not torch.cuda.is_available():
        return

    model = Sparse2FWLVNEGNN(
        input_features=8,
        hidden_features=16,
        num_layers=2,
        act=nn.SiLU,
        dropout=0.0,
        num_rbf=8,
        distance_cutoff=4.0,
        k_p=2,
        k_t=4,
        triangle_chunk_size=3,
    ).cuda()
    inputs = tuple(tensor.cuda() for tensor in _inputs())

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits, centers, virtual_features, confidence = model(*inputs)
        loss = (
            logits.float().square().mean()
            + centers.float().square().mean()
            + virtual_features.float().square().mean()
            + confidence.float().square().mean()
        )
    loss.backward()
