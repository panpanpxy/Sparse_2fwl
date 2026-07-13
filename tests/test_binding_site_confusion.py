import pytest
import torch

from src.modules.binding_site_confusion import ProposalCoverageRecall


def test_proposal_can_cover_multiple_gt_centers():
    metric = ProposalCoverageRecall(threshold=4.0, top_n=1)
    metric.update(
        pred_centers=torch.tensor([[[0.0, 0.0, 0.0]]]),
        pred_confidence=torch.tensor([[[1.0]]]),
        gt_centers=torch.tensor([[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        gt_batch=torch.tensor([0, 0]),
    )

    result = metric.compute()
    assert result["covered_gt"].item() == 2
    assert result["missed_gt"].item() == 0
    assert result["recall"].item() == pytest.approx(1.0)


def test_top_n_uses_confidence_ranking_and_mask():
    centers = torch.tensor(
        [[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]]]
    )
    confidence = torch.tensor([[0.1, 0.8, 0.9]])
    gt_centers = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    gt_batch = torch.tensor([0, 0])
    mask = torch.tensor([[True, True, False]])

    top1 = ProposalCoverageRecall(threshold=4.0, top_n=1)
    top1.update(centers, confidence, gt_centers, gt_batch, mask)
    assert top1.compute()["recall"].item() == pytest.approx(0.5)

    top2 = ProposalCoverageRecall(threshold=4.0, top_n=2)
    top2.update(centers, confidence, gt_centers, gt_batch, mask)
    assert top2.compute()["recall"].item() == pytest.approx(1.0)


def test_empty_proposals_count_all_gt_as_missed():
    metric = ProposalCoverageRecall(threshold=16.0, top_n=8)
    metric.update(
        pred_centers=torch.zeros(1, 2, 3),
        pred_confidence=torch.zeros(1, 2),
        gt_centers=torch.tensor([[1.0, 2.0, 3.0]]),
        gt_batch=torch.tensor([0]),
        pred_mask=torch.zeros(1, 2, dtype=torch.bool),
    )

    result = metric.compute()
    assert result["covered_gt"].item() == 0
    assert result["missed_gt"].item() == 1
    assert result["total_gt"].item() == 1
    assert result["recall"].item() == pytest.approx(0.0)
