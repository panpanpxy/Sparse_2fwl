# src/wrappers/coarse_bindingsites.py

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torchmetrics
from hydra.utils import instantiate
from torch import Tensor
from torch_geometric.utils import scatter
from torchmetrics import AUROC, Accuracy, JaccardIndex
from pathlib import Path

from src.modules.losses import DiceLoss
from src.modules.metrics import DCA, DCC
from src.wrappers.base import WrapperBase

from src.modules.binding_site_confusion import (
    BinaryResidueConfusion,
    CenterDetectionConfusion,
    save_confusion_json,
)

def _confidence_target_from_distance(
    dist: Tensor,
    gamma: float = 4.0,
    c0: float = 0.001,
) -> Tensor:
    """
    VN-EGNN-style confidence target:
        c = 1 - dist / (2 gamma), if dist <= gamma
        c = c0, otherwise
    """
    return torch.where(
        dist <= gamma,
        1.0 - dist / (2.0 * gamma),
        torch.full_like(dist, c0),
    )


class CoarseBindingSitesLoss(nn.Module):
    def __init__(
        self,
        segmentation_loss: nn.Module = DiceLoss(),
        center_loss: nn.Module = nn.HuberLoss(),
        confidence_loss: nn.Module = nn.MSELoss(),
        segmentation_loss_weight: float = 1.0,
        center_loss_weight: float = 1.0,
        confidence_loss_weight: float = 1.0,
        confidence_gamma: float = 4.0,
        confidence_c0: float = 0.001,
    ):
        super().__init__()
        self.segmentation_loss = segmentation_loss
        self.center_loss = center_loss
        self.confidence_loss = confidence_loss

        self.segmentation_loss_weight = segmentation_loss_weight
        self.center_loss_weight = center_loss_weight
        self.confidence_loss_weight = confidence_loss_weight

        self.confidence_gamma = confidence_gamma
        self.confidence_c0 = confidence_c0

    def forward(self, model, batch):
        out = model(batch)

        pred_seg = out["seg_logits"].squeeze(-1)
        pred_centers = out["coarse_centers"]          # [B, K, 3]
        pred_conf_logits = out["coarse_confidence"]   # [B, K, 1]
        pred_conf = torch.sigmoid(pred_conf_logits).squeeze(-1)

        y = batch["atom"].y.float()
        seg_loss = self.segmentation_loss(pred_seg, y)

        gt_centers = batch["atom"].bindingsite_center
        gt_batch = batch["atom"]["bindingsite_center_batch"]

        bsz, k, _ = pred_centers.shape
        pred_flat = pred_centers.reshape(bsz * k, 3)
        pred_batch = torch.arange(bsz, device=pred_centers.device).repeat_interleave(k)

        # Center loss:
        # For each GT center, use the nearest predicted coarse center in the same protein.
        center_losses = []
        min_dists_for_pred = []

        for b in range(bsz):
            p_b = pred_flat[pred_batch == b]       # [K, 3]
            y_b = gt_centers[gt_batch == b]        # [M_b, 3]

            if y_b.numel() == 0:
                continue

            d = torch.cdist(y_b, p_b)              # [M_b, K]
            nn_idx = d.argmin(dim=1)               # [M_b]
            center_losses.append(self.center_loss(p_b[nn_idx], y_b))

            # For confidence labels: each predicted center uses nearest GT center.
            d_pred_to_gt = d.min(dim=0).values     # [K]
            min_dists_for_pred.append(d_pred_to_gt)

        if len(center_losses) == 0:
            center_loss = pred_flat.sum() * 0.0
            confidence_loss = pred_flat.sum() * 0.0
            dist_mean = pred_flat.sum() * 0.0
        else:
            center_loss = torch.stack(center_losses).mean()

            min_dists_for_pred = torch.cat(min_dists_for_pred, dim=0).detach()
            conf_target = _confidence_target_from_distance(
                min_dists_for_pred,
                gamma=self.confidence_gamma,
                c0=self.confidence_c0,
            )

            confidence_loss = self.confidence_loss(
                pred_conf.reshape(-1)[: conf_target.numel()],
                conf_target,
            )

            dist_mean = min_dists_for_pred.mean()

        loss = (
            self.segmentation_loss_weight * seg_loss
            + self.center_loss_weight * center_loss
            + self.confidence_loss_weight * confidence_loss
        )

        loss_dict = {
            "loss": loss,
            "seg_loss": seg_loss,
            "center_loss": center_loss,
            "confidence_loss": confidence_loss,
            "dist": dist_mean,
        }

        return loss_dict, out


class CoarseBindingSitesWrapper(WrapperBase):
    """
    Lightning wrapper for stage-1 whole-protein coarse proposal training.

    This intentionally does not use virtual nodes. It predicts K coarse candidate
    centers by query-to-residue attention over whole-protein EGNN features.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.backbone = instantiate(self.hparams.backbone)
        self.loss = instantiate(self.hparams.loss)

        metrics = torchmetrics.MetricCollection(
            {
                "acc": Accuracy(task="binary"),
                "auroc": AUROC(task="binary"),
                "iou": JaccardIndex(task="binary"),
            }
        )

        self.train_seg_metrics = metrics.clone(prefix="train/")
        self.val_seg_metrics = metrics.clone(prefix="val/")

        threshold = self.hparams.threshold
        self.val_dcc = DCC(threshold=threshold)
        self.val_dca = DCA(threshold=threshold)
        self.val_dcc_ranked = DCC(threshold=threshold)
        self.val_dca_ranked = DCA(threshold=threshold)

        self.val_residue_confusion = BinaryResidueConfusion(
            threshold=self.hparams.seg_threshold
        )

        self.val_center_confusion_topm = CenterDetectionConfusion(
            threshold=self.hparams.center_threshold,
            use_top_m=True,
        )

        self.val_center_confusion_allk = CenterDetectionConfusion(
            threshold=self.hparams.center_threshold,
            use_top_m=False,
        )
        self.val_center_confusion_top8 = CenterDetectionConfusion(
            threshold=self.hparams.center_threshold,
            use_top_m=False,
            max_predictions=8,
        )
        self.val_center_confusion_top4 = CenterDetectionConfusion(
            threshold=self.hparams.center_threshold,
            use_top_m=False,
            max_predictions=4,
        )


    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        if "global_node" in batch.node_types:
            raise ValueError("CoarseBindingSitesWrapper requires a residue-only batch.")
        x_atom = batch.x_dict["atom"]
        pos_atom = batch.pos_dict["atom"] / self.hparams.scaling_factor
        edge_index_atom_atom = batch.edge_index_dict[("atom", "to", "atom")]
        batch_atom = batch["atom"].batch

        out = self.backbone(
            x_atom=x_atom,
            pos_atom=pos_atom,
            edge_index_atom_atom=edge_index_atom_atom,
            batch_atom=batch_atom,
        )

        out["coarse_centers"] = out["coarse_centers"] * self.hparams.scaling_factor
        out["residue_pos"] = out["residue_pos"] * self.hparams.scaling_factor

        return out

    def model_step(self, batch):
        loss_dict, out = self.loss(model=self, batch=batch)
        return loss_dict, out

    def training_step(self, batch, batch_idx):
        loss_dict, out = self.model_step(batch)

        self.log_dict(
            {f"train/{k}": v for k, v in loss_dict.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch["atom"].batch.unique().numel(),
        )

        self.train_seg_metrics(out["seg_logits"].squeeze(-1), batch["atom"].y)
        self.log_dict(self.train_seg_metrics, on_step=False, on_epoch=True)

        return loss_dict["loss"]

    def validation_step(self, batch, batch_idx):
        loss_dict, out = self.model_step(batch)
        
        # -------------------------
        # 1. Residue-level confusion
        # -------------------------
        seg_prob = torch.sigmoid(out["seg_logits"].squeeze(-1))
        seg_target = batch["atom"].y.long()

        self.val_residue_confusion.update(
            pred_prob=seg_prob,
            target=seg_target,
        )

        # -------------------------
        # 2. Center-level detection confusion
        # -------------------------
        coarse_centers = out["coarse_centers"]  # [B, K, 3]
        coarse_conf = torch.sigmoid(out["coarse_confidence"])  # [B, K, 1]

        self.val_center_confusion_topm.update(
            pred_centers=coarse_centers,
            pred_confidence=coarse_conf,
            gt_centers=batch["atom"].bindingsite_center,
            gt_batch=batch["atom"]["bindingsite_center_batch"],
        )
        
        self.val_center_confusion_allk.update(
            pred_centers=coarse_centers,
            pred_confidence=coarse_conf,
            gt_centers=batch["atom"].bindingsite_center,
            gt_batch=batch["atom"]["bindingsite_center_batch"],
        )
        self.val_center_confusion_top8.update(
            pred_centers=coarse_centers,
            pred_confidence=coarse_conf,
            gt_centers=batch["atom"].bindingsite_center,
            gt_batch=batch["atom"]["bindingsite_center_batch"],
        )
        self.val_center_confusion_top4.update(
            pred_centers=coarse_centers,
            pred_confidence=coarse_conf,
            gt_centers=batch["atom"].bindingsite_center,
            gt_batch=batch["atom"]["bindingsite_center_batch"],
        )

        self.log_dict(
            {f"val/{k}": v for k, v in loss_dict.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch["atom"].batch.unique().numel(),
        )

        pred_seg = out["seg_logits"].squeeze(-1)
        self.val_seg_metrics(pred_seg, batch["atom"].y)
        self.log_dict(self.val_seg_metrics, on_step=False, on_epoch=True)

        centers = out["coarse_centers"]                  # [B, K, 3]
        conf = torch.sigmoid(out["coarse_confidence"])   # [B, K, 1]

        bsz, k, _ = centers.shape
        centers_flat = centers.reshape(bsz * k, 3)
        conf_flat = conf.reshape(bsz * k, 1)
        batch_centers = torch.arange(  
            bsz,
            device=centers.device,
        ).repeat_interleave(k)

        self.val_dcc(
            coords_global_nodes=centers_flat,
            coords_bindingsites=batch["atom"].bindingsite_center,
            batch_global_nodes=batch_centers,
            batch_bindingsites=batch["atom"]["bindingsite_center_batch"],
        )

        self.val_dca(
            coords_global_nodes=centers_flat,
            coords_ligands=batch["ligand"].ligand_coords,
            ligand_ids=batch["ligand"].ligand_ids,
            batch_global_nodes=batch_centers,
            batch_ligands=batch["ligand"].ligand_coords_batch,
        )

        self.val_dcc_ranked(
            coords_global_nodes=centers_flat,
            coords_bindingsites=batch["atom"].bindingsite_center,
            batch_global_nodes=batch_centers,
            batch_bindingsites=batch["atom"]["bindingsite_center_batch"],
            global_node_confidence=conf_flat,
        )

        self.val_dca_ranked(
            coords_global_nodes=centers_flat,
            coords_ligands=batch["ligand"].ligand_coords,
            ligand_ids=batch["ligand"].ligand_ids,
            batch_global_nodes=batch_centers,
            batch_ligands=batch["ligand"].ligand_coords_batch,
            global_node_confidence=conf_flat,
        )

        self.log("val/dcc", self.val_dcc, on_step=False, on_epoch=True)
        self.log("val/dca", self.val_dca, on_step=False, on_epoch=True)
        self.log("val/dcc_ranked", self.val_dcc_ranked, on_step=False, on_epoch=True)
        self.log("val/dca_ranked", self.val_dca_ranked, on_step=False, on_epoch=True)

    def on_validation_epoch_end(self):
        residue_result = self.val_residue_confusion.compute()
        topm_result = self.val_center_confusion_topm.compute()
        allk_result = self.val_center_confusion_allk.compute()
        top8_result = self.val_center_confusion_top8.compute()
        top4_result = self.val_center_confusion_top4.compute()

        # Log residue-level confusion matrix scalars
        self.log("val/residue_tn", residue_result["tn"].float(), sync_dist=True)
        self.log("val/residue_fp", residue_result["fp"].float(), sync_dist=True)
        self.log("val/residue_fn", residue_result["fn"].float(), sync_dist=True)
        self.log("val/residue_tp", residue_result["tp"].float(), sync_dist=True)
        self.log("val/residue_precision", residue_result["precision"], sync_dist=True)
        self.log("val/residue_recall", residue_result["recall"], sync_dist=True)
        self.log("val/residue_specificity", residue_result["specificity"], sync_dist=True)
        self.log("val/residue_f1", residue_result["f1"], sync_dist=True)

        # Log center-level TP/FP/FN
        self.log("val/center_topm_tp", topm_result["tp"].float(), sync_dist=True)
        self.log("val/center_topm_fp", topm_result["fp"].float(), sync_dist=True)
        self.log("val/center_topm_fn", topm_result["fn"].float(), sync_dist=True)
        self.log("val/center_topm_precision", topm_result["precision"], sync_dist=True)
        self.log("val/center_topm_recall", topm_result["recall"], sync_dist=True)
        self.log("val/center_topm_f1", topm_result["f1"], sync_dist=True)

        self.log("val/center_allk_tp", allk_result["tp"].float(), sync_dist=True)
        self.log("val/center_allk_fp", allk_result["fp"].float(), sync_dist=True)
        self.log("val/center_allk_fn", allk_result["fn"].float(), sync_dist=True)
        self.log("val/center_allk_precision", allk_result["precision"], sync_dist=True)
        self.log("val/center_allk_recall", allk_result["recall"], sync_dist=True)
        self.log("val/center_allk_f1", allk_result["f1"], sync_dist=True)

        self.log("val/center_top8_tp", top8_result["tp"].float(), sync_dist=True)
        self.log("val/center_top8_fp", top8_result["fp"].float(), sync_dist=True)
        self.log("val/center_top8_fn", top8_result["fn"].float(), sync_dist=True)
        self.log("val/center_top8_precision", top8_result["precision"], sync_dist=True)
        self.log("val/center_top8_recall", top8_result["recall"], sync_dist=True)
        self.log("val/center_top8_f1", top8_result["f1"], sync_dist=True)

        self.log("val/center_top4_tp", top4_result["tp"].float(), sync_dist=True)
        self.log("val/center_top4_fp", top4_result["fp"].float(), sync_dist=True)
        self.log("val/center_top4_fn", top4_result["fn"].float(), sync_dist=True)
        self.log("val/center_top4_precision", top4_result["precision"], sync_dist=True)
        self.log("val/center_top4_recall", top4_result["recall"], sync_dist=True)
        self.log("val/center_top4_f1", top4_result["f1"], sync_dist=True)

        if self.trainer.is_global_zero:
            residue_matrix = self.val_residue_confusion.matrix().detach().cpu()
            topm_center_matrix = (
                self.val_center_confusion_topm.pseudo_matrix().detach().cpu()
            )
            allk_center_matrix = (
                self.val_center_confusion_allk.pseudo_matrix().detach().cpu()
            )
            top8_center_matrix = (
                self.val_center_confusion_top8.pseudo_matrix().detach().cpu()
            )
            top4_center_matrix = (
                self.val_center_confusion_top4.pseudo_matrix().detach().cpu()
            )

            print("\n[Coarse Stage] Residue-level confusion matrix")
            print("rows = GT [negative, positive], cols = Pred [negative, positive]")
            print(residue_matrix)

            print("\n[Coarse Stage] Center-level top-m pseudo confusion matrix")
            print("rows = GT [negative, positive], cols = Pred [negative, positive]")
            print("TN is undefined for center prediction, so matrix[0,0] = 0")
            print(topm_center_matrix)

            print("\n[Coarse Stage] Center-level all-k pseudo confusion matrix")
            print("rows = GT [negative, positive], cols = Pred [negative, positive]")
            print("TN is undefined for center prediction, so matrix[0,0] = 0")
            print(allk_center_matrix)

            print("\n[Coarse Stage] Center-level top-8 pseudo confusion matrix")
            print("rows = GT [negative, positive], cols = Pred [negative, positive]")
            print("TN is undefined for center prediction, so matrix[0,0] = 0")
            print(top8_center_matrix)

            print("\n[Coarse Stage] Center-level top-4 pseudo confusion matrix")
            print("rows = GT [negative, positive], cols = Pred [negative, positive]")
            print("TN is undefined for center prediction, so matrix[0,0] = 0")
            print(top4_center_matrix)

            out_path = (
                Path(self.trainer.default_root_dir)
                / "confusion_matrices"
                / f"val_epoch_{self.current_epoch}.json"
            )

            save_confusion_json(
                path=out_path,
                residue_result=residue_result,
                topm_center_result=topm_result,
                topk_center_result=allk_result,
                top8_center_result=top8_result,
                top4_center_result=top4_result,
            )

            print(f"[Coarse Stage] Saved confusion results to: {out_path}")

        self.val_residue_confusion.reset()
        self.val_center_confusion_topm.reset()
        self.val_center_confusion_allk.reset()
        self.val_center_confusion_top8.reset()
        self.val_center_confusion_top4.reset()
