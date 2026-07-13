import math

import torch
from torch import nn

from src.models.coarse_to_fine.fine_sparse_2fwl import (
    ProposalResidualCenterReadout,
)
from src.models.sparse_2fwl import Sparse2FWLPocketPredictor


def _readout(max_distance: float = 8.0, validate: bool = True):
    return ProposalResidualCenterReadout(
        hidden_features=4,
        num_rbf=3,
        max_refinement_distance=max_distance,
        dropout=0.0,
        validate_attention=validate,
    )


def _inputs(two_candidates: bool = False):
    if two_candidates:
        residue_pos = torch.tensor(
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [10.0, 1.0, 0.0]]
        )
        initial = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        edge = torch.tensor([[0, 1, 2], [0, 0, 1]])
    else:
        residue_pos = torch.tensor([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        initial = torch.tensor([[1.0, 0.0, 0.0]])
        edge = torch.tensor([[0, 1], [0, 0]])
    num_virtuals = initial.size(0)
    return dict(
        residue_features=torch.randn(residue_pos.size(0), 4),
        virtual_features=torch.randn(num_virtuals, 4),
        residue_pos=residue_pos,
        initial_virtual_pos=initial,
        edge_index_residue_virtual=edge,
        distance_rbf=torch.randn(edge.size(1), 3),
        segmentation_logits=torch.zeros(residue_pos.size(0), 1),
    )


def _set_constant_gate(module: ProposalResidualCenterReadout, gate: float):
    final = next(
        layer
        for layer in reversed(list(module.residual_scalar_head.modules()))
        if isinstance(layer, nn.Linear)
    )
    nn.init.zeros_(final.weight)
    nn.init.constant_(final.bias, math.atanh(gate))


def test_residual_center_zero_initialization_returns_proposal():
    module = _readout()
    inputs = _inputs()
    output = module(**inputs)
    torch.testing.assert_close(output.pred_centers, inputs["initial_virtual_pos"])
    torch.testing.assert_close(output.raw_delta, torch.zeros_like(output.raw_delta))
    torch.testing.assert_close(output.delta, torch.zeros_like(output.delta))
    torch.testing.assert_close(
        output.residual_gate, torch.zeros_like(output.residual_gate)
    )


def test_residual_center_is_not_forced_to_absolute_barycenter():
    module = _readout()
    _set_constant_gate(module, 0.5)
    inputs = _inputs()
    output = module(**inputs)
    residue_idx, virtual_idx = inputs["edge_index_residue_virtual"]
    relative = (
        inputs["residue_pos"][residue_idx]
        - inputs["initial_virtual_pos"][virtual_idx]
    )
    expected_delta = torch.sum(
        output.attention.unsqueeze(-1) * output.residual_gate * relative,
        dim=0,
        keepdim=True,
    )
    barycenter = torch.sum(
        output.attention.unsqueeze(-1) * inputs["residue_pos"],
        dim=0,
        keepdim=True,
    )
    torch.testing.assert_close(
        output.pred_centers,
        inputs["initial_virtual_pos"] + expected_delta,
    )
    assert not torch.allclose(output.pred_centers, barycenter)


def test_residual_center_clamps_only_aggregated_displacement():
    module = _readout(max_distance=2.0)
    _set_constant_gate(module, 0.99)
    inputs = _inputs()
    inputs["residue_pos"] = torch.tensor([[20.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    output = module(**inputs)
    assert output.clip_mask.item()
    assert output.delta.norm(dim=-1).item() <= 2.0 + 1e-6

    inputs["residue_pos"] = torch.tensor([[1.5, 0.0, 0.0], [1.5, 0.0, 0.0]])
    output = module(**inputs)
    assert not output.clip_mask.item()
    torch.testing.assert_close(output.delta, output.raw_delta)


def test_residual_center_translation_and_rotation_equivariance():
    module = _readout()
    _set_constant_gate(module, 0.5)
    inputs = _inputs(two_candidates=True)
    original = module(**inputs)

    translation = torch.tensor([3.0, -2.0, 4.0])
    translated_inputs = dict(inputs)
    translated_inputs["residue_pos"] = inputs["residue_pos"] + translation
    translated_inputs["initial_virtual_pos"] = (
        inputs["initial_virtual_pos"] + translation
    )
    translated = module(**translated_inputs)
    torch.testing.assert_close(translated.delta, original.delta)
    torch.testing.assert_close(
        translated.pred_centers, original.pred_centers + translation
    )

    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    rotated_inputs = dict(inputs)
    rotated_inputs["residue_pos"] = inputs["residue_pos"] @ rotation.T
    rotated_inputs["initial_virtual_pos"] = (
        inputs["initial_virtual_pos"] @ rotation.T
    )
    rotated = module(**rotated_inputs)
    torch.testing.assert_close(rotated.delta, original.delta @ rotation.T)
    torch.testing.assert_close(
        rotated.pred_centers, original.pred_centers @ rotation.T
    )


def test_residual_center_attention_is_candidate_local():
    output = _readout()(**_inputs(two_candidates=True))
    virtual_idx = _inputs(two_candidates=True)["edge_index_residue_virtual"][1]
    sums = output.attention.new_zeros(2)
    sums.index_add_(0, virtual_idx, output.attention)
    torch.testing.assert_close(sums, torch.ones_like(sums))


def test_zero_initialized_residual_gate_receives_gradient_then_moves():
    module = _readout()
    inputs = _inputs()
    inputs["initial_virtual_pos"] = inputs["initial_virtual_pos"].requires_grad_()
    inputs["residue_features"] = inputs["residue_features"].requires_grad_()
    inputs["virtual_features"] = inputs["virtual_features"].requires_grad_()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    output = module(**inputs)
    loss = (output.pred_centers - torch.tensor([[3.0, 0.0, 0.0]])).square().sum()
    loss.backward()
    final = next(
        layer
        for layer in reversed(list(module.residual_scalar_head.modules()))
        if isinstance(layer, nn.Linear)
    )
    assert final.weight.grad is not None
    assert torch.isfinite(final.weight.grad).all()
    assert final.weight.grad.abs().sum() > 0
    assert inputs["initial_virtual_pos"].grad is not None
    optimizer.step()
    assert module(**inputs).delta.detach().abs().sum() > 0


def test_pure_predictor_has_no_proposal_residual_readout_keys():
    pure = Sparse2FWLPocketPredictor(
        input_features=4,
        hidden_features=8,
        num_layers=1,
        act=nn.SiLU,
        num_rbf=4,
    )
    assert not any("residual_scalar_head" in key for key in pure.state_dict())
    assert not any(
        isinstance(module, ProposalResidualCenterReadout)
        for module in pure.modules()
    )
