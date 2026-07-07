import torch
import torch.nn.functional as F
from torch import Tensor


def gompertz(x: Tensor, a: float, b: float, c: float) -> Tensor:
    return a * torch.exp(-b * torch.exp(-c * x))


class HuberLoss(torch.nn.Module):
    def __init__(self, delta: float = 1.0, scaling_factor: float = 1.0):
        super(HuberLoss, self).__init__()
        self.loss = torch.nn.HuberLoss(delta=delta / scaling_factor)

    def forward(self, pred: Tensor, target: Tensor):
        return self.loss(pred, target)


class DiceLoss(torch.nn.Module):
    def __init__(self, smooth=1):
        """Dice loss.

        Args:
            smooth (int, optional): The smoothing factor for dice loss. Defaults to 1.
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, input, targets):
        probs = torch.sigmoid(input)

        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)

        intersection = (probs_flat * targets_flat).sum()
        dice_coef = (2.0 * intersection + self.smooth) / (
            probs_flat.sum() + targets_flat.sum() + self.smooth
        )
        return 1 - dice_coef


class DiceBCELoss(torch.nn.Module):
    """Class-imbalance-aware residue segmentation loss."""

    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        smooth: float = 1.0,
        pos_weight=None,
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice = DiceLoss(smooth=smooth)
        self.register_buffer(
            "pos_weight",
            None if pos_weight is None else torch.tensor(float(pos_weight)),
        )

    def forward(self, input: Tensor, targets: Tensor) -> Tensor:
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            input.view(-1),
            targets.view(-1),
            pos_weight=self.pos_weight,
        )
        return self.dice_weight * self.dice(input, targets) + self.bce_weight * bce


class ConfidenceLoss(torch.nn.Module):
    def __init__(self, gamma=4, c0=0.001):
        super(ConfidenceLoss, self).__init__()
        self.c0 = c0
        self.gamma = gamma
        self.loss = torch.nn.MSELoss()

    def forward(
        self,
        dists: Tensor,
        confs: Tensor,
    ):
        c = dists.detach().clone()
        c[c <= self.gamma] = 1 - c[c <= self.gamma] / (self.gamma * 2)
        c[c > self.gamma] = self.c0
        return self.loss(confs, c)


def center_diversity_loss(
    pred_pos: Tensor,
    confidence: Tensor,
    global_batch: Tensor,
    tau: float,
    confidence_weighted: bool,
    detach_confidence: bool,
) -> Tensor:
    total = pred_pos.new_tensor(0.0)
    count = 0
    tau = max(float(tau), 1e-8)

    for batch_idx in global_batch.unique(sorted=True):
        mask = global_batch == batch_idx
        centers = pred_pos[mask]

        if centers.shape[0] < 2:
            continue

        diff = centers[:, None, :] - centers[None, :, :]
        dist2 = (diff * diff).sum(dim=-1)
        upper = torch.triu(
            torch.ones_like(dist2, dtype=torch.bool),
            diagonal=1,
        )
        penalty = torch.exp(-dist2[upper] / tau)

        if confidence_weighted:
            conf_score = torch.sigmoid(confidence[mask].view(-1))
            if detach_confidence:
                conf_score = conf_score.detach()
            pair_weight = conf_score[:, None] * conf_score[None, :]
            penalty = penalty * pair_weight[upper]

        total = total + penalty.mean()
        count += 1

    if count == 0:
        return pred_pos.sum() * 0.0

    return total / count


def confidence_ranking_loss(
    pred_pos: Tensor,
    confidence: Tensor,
    gt_centers: Tensor,
    pred_global_batch: Tensor,
    gt_global_batch: Tensor,
    distance_margin: float,
    confidence_margin: float,
) -> Tensor:
    total = pred_pos.new_tensor(0.0)
    count = 0

    for batch_idx in pred_global_batch.unique(sorted=True):
        pred_mask = pred_global_batch == batch_idx
        gt_mask = gt_global_batch == batch_idx

        centers = pred_pos[pred_mask]
        scores = confidence[pred_mask].view(-1)
        gt = gt_centers[gt_mask]

        if centers.shape[0] < 2 or gt.shape[0] == 0:
            continue

        with torch.no_grad():
            dist = torch.cdist(centers.float(), gt.float()).min(dim=1).values

        better = dist[:, None] + distance_margin < dist[None, :]
        if not better.any():
            continue

        s_good = scores[:, None].expand_as(better)[better]
        s_bad = scores[None, :].expand_as(better)[better]
        total = total + F.softplus(s_bad - s_good + confidence_margin).mean()
        count += 1

    if count == 0:
        return pred_pos.sum() * 0.0

    return total / count
