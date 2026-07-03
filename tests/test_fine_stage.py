import torch
from torch_geometric.data import Batch, HeteroData

from src.modules.fine_stage_losses import (
    fine_center_distance_loss,
    fine_confidence_loss,
    merge_local_segmentation_by_max,
    dice_bce_loss_from_prob,
)
from src.modules.fine_stage_sampling import (
    build_fine_stage_batch,
    scheduled_sample_initial_centers,
    select_topk_coarse_candidates,
    teacher_forcing_probability,
)


def _toy_batch():
    data = HeteroData()
    data["atom"].x = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.5, 0.5],
        ]
    )
    data["atom"].pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ]
    )
    data["atom"].y = torch.tensor([1.0, 0.0, 1.0, 0.0])
    data["atom"].bindingsite_center = torch.tensor([[0.0, 0.0, 0.0]])
    data["atom", "to", "atom"].edge_index = torch.tensor(
        [
            [0, 1, 2, 3],
            [1, 0, 3, 2],
        ],
        dtype=torch.long,
    )
    data["ligand"].ligand_coords = torch.tensor([[0.0, 0.0, 0.0]])
    data["ligand"].ligand_ids = torch.tensor([0.0])
    data.protein_name = "toy"
    return Batch.from_data_list(
        [data],
        follow_batch=["bindingsite_center", "ligand_coords", "ligand_ids"],
    )


def test_select_topk_coarse_candidates_per_protein():
    centers = torch.arange(24, dtype=torch.float32).view(8, 3)
    confidence = torch.tensor([0.0, 4.0, 1.0, 3.0, 10.0, 8.0, 9.0, 7.0])
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

    topk = select_topk_coarse_candidates(
        coarse_centers=centers,
        coarse_confidence=confidence,
        coarse_batch=batch,
        top_k=2,
    )

    assert topk["centers"].shape == (4, 3)
    assert topk["indices"].tolist() == [1, 3, 4, 6]
    assert topk["batch"].tolist() == [0, 0, 1, 1]


def test_scheduled_sampling_probability_and_validation_behavior():
    assert teacher_forcing_probability(0, 100) == 0.75
    assert teacher_forcing_probability(100, 100) == 0.25
    assert teacher_forcing_probability(200, 100) == 0.25

    coarse = torch.tensor([[1.0, 0.0, 0.0], [7.0, 0.0, 0.0]])
    coarse_batch = torch.tensor([0, 0])
    gt = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    gt_batch = torch.tensor([0, 0])

    val_sample = scheduled_sample_initial_centers(
        coarse_centers=coarse,
        coarse_batch=coarse_batch,
        gt_centers=gt,
        gt_center_batch=gt_batch,
        p_tf=1.0,
        sigma=0.0,
        training=False,
    )
    torch.testing.assert_close(val_sample["z0"], coarse)
    assert not val_sample["use_teacher"].any()

    train_sample = scheduled_sample_initial_centers(
        coarse_centers=coarse,
        coarse_batch=coarse_batch,
        gt_centers=gt,
        gt_center_batch=gt_batch,
        p_tf=1.0,
        sigma=0.0,
        training=True,
    )
    torch.testing.assert_close(train_sample["z0"], gt)
    assert train_sample["use_teacher"].all()


def test_build_fine_stage_batch_uses_z0_for_virtual_and_crop():
    batch = _toy_batch()
    z0 = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    candidate_batch = torch.tensor([0, 0])
    coarse_confidence = torch.tensor([0.0, 2.0])
    coarse_seg_logits = torch.zeros(4, 1)

    fine_batch = build_fine_stage_batch(
        batch=batch,
        z0=z0,
        candidate_batch=candidate_batch,
        coarse_confidence=coarse_confidence,
        coarse_seg_logits=coarse_seg_logits,
        crop_radius=1.1,
        include_coarse_seg_prob=True,
    )

    torch.testing.assert_close(fine_batch["pos_virtual"], z0)
    assert fine_batch["x_residue"].shape == (4, 3)
    assert fine_batch["x_virtual"].shape == (2, 3)
    torch.testing.assert_close(
        fine_batch["x_virtual"][:, -1],
        torch.sigmoid(coarse_confidence),
    )
    assert fine_batch["edge_index_residue_virtual"].shape == (2, 4)
    assert int(fine_batch["edge_index_residue_virtual"][1].max()) < 2
    assert torch.all(
        torch.bincount(fine_batch["edge_index_residue_virtual"][1], minlength=2) > 0
    )
    assert fine_batch["local_to_global_residue"].tolist() == [0, 1, 2, 3]


def test_fine_stage_losses_are_finite_and_conf_targets_bounded():
    local_logits = torch.tensor([[0.0], [2.0], [-2.0]])
    local_to_global = torch.tensor([0, 0, 1])
    global_labels = torch.tensor([1.0, 0.0, 1.0])

    merged_prob, covered = merge_local_segmentation_by_max(
        local_logits=local_logits,
        local_to_global_residue=local_to_global,
        num_global_residues=global_labels.numel(),
    )
    assert covered.tolist() == [True, True, False]
    seg_loss = dice_bce_loss_from_prob(
        merged_prob[covered],
        global_labels[covered],
    )
    assert torch.isfinite(seg_loss)

    pred = torch.tensor(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
    )
    pred_batch = torch.tensor([0, 0, 1])
    gt = torch.tensor([[1.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
    gt_batch = torch.tensor([0, 1])

    dist_loss = fine_center_distance_loss(pred, pred_batch, gt, gt_batch, delta=1.0)
    torch.testing.assert_close(dist_loss, torch.tensor(1.0))

    conf_loss, target = fine_confidence_loss(
        pred_centers=pred,
        conf_logits=torch.zeros(3, 1),
        pred_batch=pred_batch,
        gt_centers=gt,
        gt_batch=gt_batch,
        gamma=4.0,
        c0=0.001,
    )
    assert torch.isfinite(conf_loss)
    assert torch.all(target >= 0.001)
    assert torch.all(target <= 1.0)
