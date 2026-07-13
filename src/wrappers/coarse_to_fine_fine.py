from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import torch
import torchmetrics
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn
from torchmetrics import AUROC, Accuracy, JaccardIndex

from src.modules.fine_stage_losses import (
    fine_center_distance_loss,
    fine_confidence_loss,
    fine_segmentation_loss,
    pred_to_gt_min_dist_mean,
)
from src.modules.fine_stage_sampling import (
    build_fine_stage_batch,
    scheduled_sample_initial_centers,
    select_topk_coarse_candidates,
    teacher_forcing_probability,
)
from src.modules.metrics import DCA, DCC
from src.wrappers.base import WrapperBase
from src.wrappers.coarse_bindingsites import CoarseBindingSitesWrapper
from src.wrappers.coarse_cluster_bindingsites import CoarseClusterBindingSitesWrapper


def _load_class(path: str) -> type:
    module_name, class_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def _select_config_value(cfg: Any, path: str, default: Any = None) -> Any:
    if isinstance(cfg, DictConfig):
        value = OmegaConf.select(cfg, path)
        return default if value is None else value

    value = cfg
    for key in path.split("."):
        if isinstance(value, dict):
            value = value.get(key, default)
        else:
            value = getattr(value, key, default)
        if value is default:
            return default
    return value


def _torch_load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _load_trusted_lightning_checkpoint(wrapper_cls: type, path: Path) -> nn.Module:
    original_torch_load = torch.load

    def torch_load_with_full_checkpoint(*args, **kwargs):
        kwargs["weights_only"] = False
        return original_torch_load(*args, **kwargs)

    try:
        torch.load = torch_load_with_full_checkpoint
        try:
            return wrapper_cls.load_from_checkpoint(
                str(path),
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            return wrapper_cls.load_from_checkpoint(str(path), map_location="cpu")
    finally:
        torch.load = original_torch_load


class FineStageSparse2FWLWrapper(WrapperBase):
    """Stage-2 coarse-to-fine wrapper for sparse 2-FWL pocket prediction."""

    backbone: nn.Module
    coarse_model: nn.Module

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.backbone = instantiate(self.hparams.backbone)
        if getattr(self.hparams, "compile", False):
            self.backbone = torch.compile(
                self.backbone,
                fullgraph=False,
                dynamic=True,
            )

        self.coarse_model = self._load_coarse_model()
        self._freeze_coarse_model()

        metrics = torchmetrics.MetricCollection(
            {
                "acc": Accuracy(task="binary"),
                "auroc": AUROC(task="binary"),
                "iou": JaccardIndex(task="binary"),
            }
        )
        self.train_seg_metrics = metrics.clone(prefix="train/")
        self.val_seg_metrics = metrics.clone(prefix="val/")

        threshold = getattr(self.hparams, "threshold", 4.0)
        self.val_dcc = DCC(threshold=threshold)
        self.val_dca = DCA(threshold=threshold)
        self.val_dcc_ranked = DCC(threshold=threshold)
        self.val_dca_ranked = DCA(threshold=threshold)

    def _fine_stage_value(self, name: str, default: Any = None) -> Any:
        return _select_config_value(self.hparams, f"fine_stage.{name}", default)

    def _load_coarse_model(self) -> nn.Module:
        ckpt_path = Path(str(getattr(self.hparams, "coarse_ckpt_path", "")))
        if not ckpt_path.exists():
            raise FileNotFoundError(
                "Stage-2 fine training requires model.coarse_ckpt_path to point "
                f"to an existing coarse checkpoint, got: {ckpt_path}"
            )

        wrapper_target = getattr(self.hparams, "coarse_wrapper_target", None)
        if wrapper_target:
            wrapper_cls = _load_class(str(wrapper_target))
        else:
            checkpoint = _torch_load_checkpoint(ckpt_path)
            hparams = checkpoint.get("hyper_parameters", {})
            backbone_target = _select_config_value(hparams, "backbone._target_")
            if backbone_target == "src.models.coarse_to_fine.coarse_egnn.CoarseEGNNProposal":
                wrapper_cls = CoarseBindingSitesWrapper
            elif (
                backbone_target
                == "src.models.coarse_to_fine.coarse_egnn_seg.CoarseEGNNSegmentation"
            ):
                wrapper_cls = CoarseClusterBindingSitesWrapper
            else:
                raise RuntimeError(
                    "Could not infer the coarse wrapper class from checkpoint "
                    f"{ckpt_path}. Set model.coarse_wrapper_target explicitly."
                )

        return _load_trusted_lightning_checkpoint(wrapper_cls, ckpt_path)

    def _freeze_coarse_model(self) -> None:
        if not bool(self._fine_stage_value("freeze_coarse", True)):
            raise ValueError("Stage-2 fine training requires fine_stage.freeze_coarse=true.")
        self.coarse_model.eval()
        for parameter in self.coarse_model.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.coarse_model.eval()
        return self

    def on_after_backward(self) -> None:
        bad_grads = [
            name
            for name, parameter in self.coarse_model.named_parameters()
            if parameter.grad is not None
        ]
        if bad_grads:
            raise RuntimeError(
                "Frozen coarse model received gradients during Stage-2: "
                + ", ".join(bad_grads[:5])
            )

    def forward(self, batch: Any) -> dict[str, Tensor]:
        _, outputs = self._shared_step(batch=batch, training=False)
        return outputs

    def _run_coarse_model(self, batch: Any) -> dict[str, Tensor]:
        self.coarse_model.eval()
        with torch.no_grad():
            coarse_out = self.coarse_model(batch)
        return coarse_out

    def _coarse_confidence_to_logits(
        self,
        coarse_out: dict[str, Tensor],
        confidence: Tensor,
    ) -> Tensor:
        mode = getattr(self.hparams, "coarse_confidence_is_logits", None)
        if mode is None:
            is_logits = "coarse_mask" not in coarse_out
        else:
            is_logits = bool(mode)
        if is_logits:
            return confidence
        return torch.logit(confidence.clamp(1e-6, 1.0 - 1e-6))

    def _coarse_segmentation_logits(self, coarse_out: dict[str, Tensor]) -> Tensor:
        if "seg_logits" in coarse_out:
            return coarse_out["seg_logits"].detach()
        if "seg_prob" in coarse_out:
            return torch.logit(coarse_out["seg_prob"].detach().clamp(1e-6, 1.0 - 1e-6))
        raise RuntimeError("Coarse model output must include seg_logits or seg_prob.")

    def _flatten_coarse_outputs(
        self,
        coarse_out: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        if "coarse_centers" not in coarse_out:
            raise RuntimeError("Coarse model output is missing coarse_centers.")
        if "coarse_confidence" not in coarse_out:
            raise RuntimeError("Coarse model output is missing coarse_confidence.")

        centers = coarse_out["coarse_centers"].detach()
        confidence = coarse_out["coarse_confidence"].detach()
        if centers.ndim == 3:
            batch_size, num_candidates, _ = centers.shape
            candidate_batch = torch.arange(
                batch_size,
                device=centers.device,
                dtype=torch.long,
            ).repeat_interleave(num_candidates)
            centers = centers.reshape(batch_size * num_candidates, 3)
            confidence = confidence.reshape(batch_size * num_candidates)
            if "coarse_mask" in coarse_out:
                mask = coarse_out["coarse_mask"].detach().reshape(-1).bool()
                centers = centers[mask]
                confidence = confidence[mask]
                candidate_batch = candidate_batch[mask]
        elif centers.ndim == 2:
            confidence = confidence.reshape(-1)
            batch_key = None
            for key in ("coarse_batch", "candidate_batch", "batch"):
                if key in coarse_out:
                    batch_key = key
                    break
            if batch_key is None:
                raise RuntimeError(
                    "Flat coarse_centers require coarse_batch/candidate_batch in output."
                )
            candidate_batch = coarse_out[batch_key].detach().view(-1).long()
        else:
            raise RuntimeError(f"Unsupported coarse_centers shape: {centers.shape}")

        confidence_logits = self._coarse_confidence_to_logits(
            coarse_out=coarse_out,
            confidence=confidence,
        )
        return {
            "seg_logits": self._coarse_segmentation_logits(coarse_out),
            "centers": centers,
            "confidence": confidence_logits,
            "batch": candidate_batch,
        }

    def _teacher_forcing_probability(self, training: bool) -> float:
        if not training:
            return 0.0
        if str(self._fine_stage_value("stage", "stage2")) != "stage2":
            return 0.0
        return teacher_forcing_probability(
            current_epoch=int(self.current_epoch),
            total_stage2_epochs=int(self._fine_stage_value("stage2_epochs", 1)),
            p_max=float(self._fine_stage_value("p_tf_max", 0.75)),
            p_min=float(self._fine_stage_value("p_tf_min", 0.25)),
        )

    def _shared_step(
        self,
        batch: Any,
        training: bool,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        if "global_node" in batch.node_types:
            raise ValueError("FineStageSparse2FWLWrapper requires residue-only input.")
        coarse_out = self._run_coarse_model(batch)
        coarse = self._flatten_coarse_outputs(coarse_out)

        top_k = int(self._fine_stage_value("top_k", 8))
        topk = select_topk_coarse_candidates(
            coarse_centers=coarse["centers"],
            coarse_confidence=coarse["confidence"],
            coarse_batch=coarse["batch"],
            top_k=top_k,
        )
        batch_size = int(batch["atom"].batch.unique().numel())
        expected_topk = batch_size * top_k
        if topk["centers"].size(0) != expected_topk:
            raise RuntimeError(
                f"Expected batch_size * top_k = {expected_topk} fine candidates, "
                f"got {topk['centers'].size(0)}."
            )

        p_tf = self._teacher_forcing_probability(training=training)
        sample = scheduled_sample_initial_centers(
            coarse_centers=topk["centers"].detach(),
            coarse_batch=topk["batch"],
            gt_centers=batch["atom"].bindingsite_center,
            gt_center_batch=batch["atom"]["bindingsite_center_batch"],
            p_tf=p_tf,
            sigma=float(self._fine_stage_value("teacher_noise_sigma", 1.0)),
            training=training and p_tf > 0.0,
        )

        residue_x = batch.x_dict["atom"]
        if bool(self._fine_stage_value("include_coarse_seg_prob", True)):
            residue_x = torch.cat(
                [residue_x, torch.sigmoid(coarse["seg_logits"].view(-1, 1))], dim=-1
            )
        original_residue_index = getattr(
            batch["atom"], "original_residue_id", None
        )
        fine_batch = self.backbone(
            residue_x=residue_x,
            residue_pos=batch.pos_dict["atom"],
            residue_batch=batch["atom"].batch,
            residue_edge_index=batch.edge_index_dict[("atom", "to", "atom")],
            init_centers=sample["z0"],
            init_center_batch=topk["batch"],
            init_center_scores=topk["confidence"],
            original_residue_index=original_residue_index,
        )
        fine_batch["gt_centers"] = batch["atom"].bindingsite_center
        fine_batch["gt_center_batch"] = batch["atom"]["bindingsite_center_batch"]
        seg_logits_f = fine_batch["segmentation_logits"]
        pred_centers_f = fine_batch["pred_centers"]
        virtual_features_f = fine_batch["virtual_features"]
        conf_logits_f = fine_batch["confidence_logits"]
        if pred_centers_f.shape != fine_batch["pos_virtual"].shape:
            raise RuntimeError(
                "Fine predicted centers must match pos_virtual shape: "
                f"{pred_centers_f.shape} vs {fine_batch['pos_virtual'].shape}"
            )

        seg_loss_f, merged_seg_prob, covered_mask = fine_segmentation_loss(
            local_logits=seg_logits_f,
            local_to_global_residue=fine_batch["local_to_global_residue"],
            global_labels=batch["atom"].y,
        )
        dist_loss_f = fine_center_distance_loss(
            pred_centers=pred_centers_f,
            pred_batch=fine_batch["virtual_to_protein_batch"],
            gt_centers=fine_batch["gt_centers"],
            gt_batch=fine_batch["gt_center_batch"],
        )
        conf_loss_f, conf_target = fine_confidence_loss(
            pred_centers=pred_centers_f,
            conf_logits=conf_logits_f,
            pred_batch=fine_batch["virtual_to_protein_batch"],
            gt_centers=fine_batch["gt_centers"],
            gt_batch=fine_batch["gt_center_batch"],
            gamma=float(self._fine_stage_value("gamma", 4.0)),
            c0=float(self._fine_stage_value("c0", 0.001)),
        )

        loss = (
            float(self._fine_stage_value("lambda_seg", 1.0)) * seg_loss_f
            + float(self._fine_stage_value("lambda_dist", 1.0)) * dist_loss_f
            + float(self._fine_stage_value("lambda_conf", 1.0)) * conf_loss_f
        )
        if not torch.isfinite(loss):
            raise RuntimeError("Stage-2 fine loss is not finite.")
        c0 = float(self._fine_stage_value("c0", 0.001))
        if (conf_target < c0).any() or (conf_target > 1.0).any():
            raise RuntimeError("Fine confidence target left the expected [c0, 1] range.")

        fine_min_dist = pred_to_gt_min_dist_mean(
            pred_centers=pred_centers_f.detach(),
            pred_batch=fine_batch["virtual_to_protein_batch"],
            gt_centers=fine_batch["gt_centers"],
            gt_batch=fine_batch["gt_center_batch"],
        )
        delta_norm = fine_batch["refinement_delta"].norm(dim=-1)
        raw_delta_norm = fine_batch["raw_refinement_delta"].norm(dim=-1)
        gate = fine_batch["residual_gate"].view(-1)
        attention = fine_batch["center_attention"].view(-1)
        virtual_idx = fine_batch["edge_index_residue_virtual"][1]
        attention_entropy = attention.new_zeros(pred_centers_f.size(0))
        attention_entropy.index_add_(
            0,
            virtual_idx,
            -attention * torch.log(attention.clamp_min(1e-8)),
        )

        loss_dict = {
            "loss": loss,
            "seg_loss_f": seg_loss_f,
            "dist_loss_f": dist_loss_f,
            "conf_loss_f": conf_loss_f,
            "p_tf": pred_centers_f.new_tensor(p_tf),
            "teacher_ratio_actual": sample["use_teacher"].float().mean(),
            "coarse_top16_mean_conf": torch.sigmoid(topk["confidence"]).mean(),
            "fine_pred_to_gt_min_dist_mean": fine_min_dist,
            "fine/refinement_delta_norm_mean": delta_norm.mean(),
            "fine/refinement_delta_norm_max": delta_norm.max(),
            "fine/raw_refinement_delta_norm_mean": raw_delta_norm.mean(),
            "fine/refinement_clip_ratio": fine_batch[
                "refinement_clip_mask"
            ].float().mean(),
            "fine/residual_gate_abs_mean": gate.abs().mean(),
            "fine/residual_gate_std": gate.std(unbiased=False),
            "fine/center_attention_entropy": attention_entropy.mean(),
        }
        outputs = {
            "seg_logits_f": seg_logits_f,
            "merged_seg_prob": merged_seg_prob,
            "covered_mask": covered_mask,
            "pred_centers_f": pred_centers_f,
            "virtual_features_f": virtual_features_f,
            "conf_logits_f": conf_logits_f,
            "conf_prob_f": torch.sigmoid(conf_logits_f),
            "fine_batch": fine_batch,
            "sample": sample,
            "topk": topk,
        }
        return loss_dict, outputs

    def training_step(self, batch: Any, batch_idx: int) -> Tensor:
        loss_dict, outputs = self._shared_step(batch=batch, training=True)
        batch_size = batch["atom"].batch.unique().numel()
        self.log_dict(
            {f"train/{key}": value for key, value in loss_dict.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch_size,
        )

        covered = outputs["covered_mask"]
        self.train_seg_metrics(
            outputs["merged_seg_prob"][covered],
            batch["atom"].y[covered].long(),
        )
        self.log_dict(self.train_seg_metrics, on_step=False, on_epoch=True)

        return loss_dict["loss"]

    def validation_step(self, batch: Any, batch_idx: int) -> Tensor:
        loss_dict, outputs = self._shared_step(batch=batch, training=False)
        batch_size = batch["atom"].batch.unique().numel()
        self.log_dict(
            {f"val/{key}": value for key, value in loss_dict.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch_size,
        )

        covered = outputs["covered_mask"]
        self.val_seg_metrics(
            outputs["merged_seg_prob"][covered],
            batch["atom"].y[covered].long(),
        )
        self.log_dict(self.val_seg_metrics, on_step=False, on_epoch=True)

        fine_batch = outputs["fine_batch"]
        pred_centers = outputs["pred_centers_f"]
        conf_prob = outputs["conf_prob_f"]
        pred_batch = fine_batch["virtual_to_protein_batch"]

        self.val_dcc(
            coords_global_nodes=pred_centers,
            coords_bindingsites=fine_batch["gt_centers"],
            batch_global_nodes=pred_batch,
            batch_bindingsites=fine_batch["gt_center_batch"],
        )
        self.val_dcc_ranked(
            coords_global_nodes=pred_centers,
            coords_bindingsites=fine_batch["gt_centers"],
            batch_global_nodes=pred_batch,
            batch_bindingsites=fine_batch["gt_center_batch"],
            global_node_confidence=conf_prob,
        )

        if hasattr(batch["ligand"], "ligand_coords"):
            self.val_dca(
                coords_global_nodes=pred_centers,
                coords_ligands=batch["ligand"].ligand_coords,
                ligand_ids=batch["ligand"].ligand_ids,
                batch_global_nodes=pred_batch,
                batch_ligands=batch["ligand"].ligand_coords_batch,
            )
            self.val_dca_ranked(
                coords_global_nodes=pred_centers,
                coords_ligands=batch["ligand"].ligand_coords,
                ligand_ids=batch["ligand"].ligand_ids,
                batch_global_nodes=pred_batch,
                batch_ligands=batch["ligand"].ligand_coords_batch,
                global_node_confidence=conf_prob,
            )

        self.log("val/dcc", self.val_dcc, on_step=False, on_epoch=True)
        self.log("val/dcc_ranked", self.val_dcc_ranked, on_step=False, on_epoch=True)
        self.log("val/dca", self.val_dca, on_step=False, on_epoch=True)
        self.log("val/dca_ranked", self.val_dca_ranked, on_step=False, on_epoch=True)
        return loss_dict["loss"]

    def predict_step(
        self,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> list[dict[str, Tensor]]:
        _, outputs = self._shared_step(batch=batch, training=False)
        pred_centers = outputs["pred_centers_f"]
        conf_prob = outputs["conf_prob_f"].view(-1)
        pred_batch = outputs["fine_batch"]["virtual_to_protein_batch"].view(-1).long()
        protein_names = batch["protein_name"]

        batch_outputs: list[dict[str, Tensor]] = []
        for protein_idx in pred_batch.unique(sorted=True):
            protein_idx_int = int(protein_idx.item())
            mask = pred_batch == protein_idx
            batch_outputs.append(
                {
                    "protein_name": [protein_names[protein_idx_int]]
                    * int(mask.sum().item()),
                    "coords": pred_centers[mask],
                    "confidence_0": conf_prob[mask],
                }
            )

        return batch_outputs
