from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torchmetrics
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import Tensor, nn
from torchmetrics import AUROC, Accuracy, JaccardIndex

from src.modules.fine_stage_losses import (
    coarse_stage_loss_from_outputs,
    fine_center_distance_loss,
    fine_confidence_loss,
    fine_segmentation_loss,
    fine_to_coarse_ranking_loss,
    pred_to_gt_min_dist_mean,
    pred_to_gt_min_distance_per_prediction,
)
from src.modules.fine_stage_sampling import (
    build_stage3_fine_batch,
    select_topk_coarse_candidates_stage3,
)
from src.modules.metrics import DCA, DCC
from src.wrappers.base import WrapperBase
from src.wrappers.coarse_bindingsites import CoarseBindingSitesWrapper
from src.wrappers.coarse_cluster_bindingsites import CoarseClusterBindingSitesWrapper
from src.wrappers.coarse_to_fine_fine import (
    _load_class,
    _load_trusted_lightning_checkpoint,
    _select_config_value,
    _torch_load_checkpoint,
)


def _stage3_mlp(
    in_features: int,
    hidden_features: int,
    out_features: int,
    dropout: float,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_features, hidden_features),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_features, out_features),
        nn.LayerNorm(out_features),
    )


class Stage3CoarseToFineSparse2FWLWrapper(WrapperBase):
    """ partial joint fine-tuning for coarse-to-fine sparse 2-FWL.

    TopK and crop membership are hard/non-differentiable. The selected coarse
    centers, confidence logits, candidate features, residue features, and
    segmentation logits are passed to the fine model without detaching.
    """

    backbone: nn.Module
    coarse_model: nn.Module

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self._fine_checkpoint = self._load_fine_checkpoint()
        self.backbone = self._instantiate_fine_backbone()
        if bool(self._stage3_value("load_fine_backbone", True)):
            self._load_fine_backbone()

        fine_input_features = int(self.backbone.input_features)
        stage3 = self.hparams.stage3
        residue_in_dim = int(stage3.raw_input_features)
        if bool(stage3.include_coarse_seg_prob):
            residue_in_dim += 1
        if bool(stage3.include_coarse_residue_features):
            residue_in_dim += int(stage3.coarse_residue_feature_dim)

        virtual_in_dim = 2
        if bool(stage3.include_coarse_candidate_features):
            virtual_in_dim += int(stage3.coarse_feature_dim)

        self.stage3_candidate_encoder = None
        if bool(stage3.include_coarse_candidate_features) and bool(
            self._stage3_value("learn_candidate_encoder", True)
        ):
            coarse_feature_dim = int(stage3.coarse_feature_dim)
            candidate_context_dim = coarse_feature_dim + 8
            candidate_hidden_dim = int(
                self._stage3_value("candidate_encoder_hidden_dim", coarse_feature_dim)
            )
            candidate_dropout = float(
                self._stage3_value("candidate_encoder_dropout", 0.1)
            )
            self.stage3_candidate_encoder = _stage3_mlp(
                in_features=candidate_context_dim,
                hidden_features=candidate_hidden_dim,
                out_features=coarse_feature_dim,
                dropout=candidate_dropout,
            )

        self.stage3_residue_adapter = nn.Linear(residue_in_dim, fine_input_features)
        self.stage3_virtual_adapter = nn.Linear(virtual_in_dim, fine_input_features)

        if getattr(self.hparams, "compile", False):
            self.backbone = torch.compile(
                self.backbone,
                fullgraph=False,
                dynamic=True,
            )

        self.coarse_model = self._load_coarse_model()
        self._apply_freezing()
        self._warned_missing_coarse_features = False
        self._warned_missing_residue_features = False
        self._stage3_warnings: set[str] = set()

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
        self.val_coarse_dcc_ranked = DCC(threshold=threshold)
        self.val_coarse_dca_ranked = DCA(threshold=threshold)

    def _stage3_value(self, name: str, default: Any = None) -> Any:
        return _select_config_value(self.hparams, f"stage3.{name}", default)

    def _lr_value(self, name: str, default: float) -> float:
        value = getattr(self.hparams, name, None)
        if value is None:
            value = self._stage3_value(name, default)
        return float(value)

    def _load_coarse_model(self) -> nn.Module:
        ckpt_path = Path(str(getattr(self.hparams, "coarse_ckpt_path", "")))
        if not ckpt_path.exists():
            raise FileNotFoundError(
                "Stage-3 training requires model.coarse_ckpt_path to point to "
                f"an existing Stage-1 coarse checkpoint, got: {ckpt_path}"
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
                    "Could not infer the Stage-1 coarse wrapper class from "
                    f"checkpoint {ckpt_path}. Set model.coarse_wrapper_target explicitly."
                )

        model = _load_trusted_lightning_checkpoint(wrapper_cls, ckpt_path)
        model.train()
        return model

    @staticmethod
    def _normalize_checkpoint_keys(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        normalized = state_dict
        if all(key.startswith("module.") for key in normalized):
            normalized = {
                key.removeprefix("module."): value for key, value in normalized.items()
            }
        if all(key.startswith("model.") for key in normalized):
            normalized = {
                key.removeprefix("model."): value for key, value in normalized.items()
            }
        return normalized

    def _load_fine_checkpoint(self) -> dict[str, Any]:
        ckpt_path = Path(str(getattr(self.hparams, "fine_ckpt_path", "")))
        if not ckpt_path.exists():
            raise FileNotFoundError(
                "Stage-3 training requires model.fine_ckpt_path to point to "
                f"an existing Stage-2 fine checkpoint, got: {ckpt_path}"
            )
        return _torch_load_checkpoint(ckpt_path)

    def _instantiate_fine_backbone(self) -> nn.Module:
        hparams = self._fine_checkpoint.get("hyper_parameters", {})
        backbone_cfg = _select_config_value(hparams, "backbone")
        if (
            _select_config_value(backbone_cfg, "_target_")
            in {
                "src.models.coarse_to_fine.fine_model.CoarseToFineSparse2FWL",
                "src.models.coarse_to_fine.coarse_to_fine.CoarseToFineSparse2FWL",
            }
        ):
            backbone_cfg = _select_config_value(backbone_cfg, "backbone")
        if backbone_cfg is None:
            backbone_cfg = self.hparams.backbone
            print(
                "[stage3] fine checkpoint has no hyper_parameters.backbone; "
                "falling back to model.backbone from the Stage-3 config."
            )
        else:
            if OmegaConf.is_config(backbone_cfg):
                backbone_cfg = OmegaConf.to_container(backbone_cfg, resolve=True)
            backbone_cfg = OmegaConf.create(backbone_cfg)
            target = str(_select_config_value(backbone_cfg, "_target_", ""))
            if "sparse_2fwl" in target and not target.endswith(
                "FineSparse2FWLRefiner"
            ):
                backbone_cfg._target_ = (
                    "src.models.coarse_to_fine.fine_sparse_2fwl."
                    "FineSparse2FWLRefiner"
                )
        return instantiate(backbone_cfg)

    def _load_fine_backbone(self) -> None:
        ckpt_path = Path(str(getattr(self.hparams, "fine_ckpt_path", "")))
        state_dict = self._fine_checkpoint.get("state_dict", self._fine_checkpoint)
        state_dict = self._normalize_checkpoint_keys(state_dict)

        current_state = self.backbone.state_dict()
        backbone_state = {}
        for key, value in state_dict.items():
            candidates = [key]
            if key.startswith("backbone.backbone."):
                candidates.append(key.removeprefix("backbone.backbone."))
            if key.startswith("backbone."):
                candidates.append(key.removeprefix("backbone."))
            candidates.extend(
                f"core.{candidate}"
                for candidate in tuple(candidates)
                if not candidate.startswith("core.")
            )
            for candidate in candidates:
                if candidate in current_state:
                    backbone_state[candidate] = value
                    break

        if not backbone_state:
            raise RuntimeError(
                "fine_ckpt_path did not contain Stage-2 fine backbone weights. "
                "Expected checkpoint state_dict keys starting with 'backbone.' "
                "or raw Sparse2FWL core keys. "
                f"Checkpoint: {ckpt_path}"
            )

        compatible_state = {}
        incompatible = []
        for key, value in backbone_state.items():
            if key not in current_state:
                continue
            if current_state[key].shape != value.shape:
                incompatible.append(
                    f"{key}: checkpoint {tuple(value.shape)} != model {tuple(current_state[key].shape)}"
                )
                continue
            compatible_state[key] = value

        if incompatible:
            print(
                "[stage3] Fine backbone skipped incompatible checkpoint keys: "
                + "; ".join(incompatible[:10])
            )

        missing, unexpected = self.backbone.load_state_dict(compatible_state, strict=False)
        loaded_keys = len(compatible_state) - len(unexpected)
        if loaded_keys <= 0:
            raise RuntimeError(
                f"No compatible fine backbone weights were loaded from {ckpt_path}."
            )
        if missing:
            print(
                "[stage3] Fine backbone missing checkpoint keys: "
                + ", ".join(missing[:10])
            )
        if unexpected:
            print(
                "[stage3] Fine backbone ignored unexpected checkpoint keys: "
                + ", ".join(unexpected[:10])
            )

    def _apply_freezing(self) -> None:
        if bool(self._stage3_value("freeze_fine_backbone", False)):
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)

        if bool(self._stage3_value("freeze_coarse_encoder", False)):
            for name, parameter in self.coarse_model.named_parameters():
                if (
                    name.startswith("backbone.input_mapping")
                    or name.startswith("backbone.layers")
                    or ".input_mapping" in name
                    or ".layers." in name
                ):
                    parameter.requires_grad_(False)

        if bool(self._stage3_value("freeze_coarse_seg_head", False)):
            for name, parameter in self.coarse_model.named_parameters():
                if "seg_head" in name or "segmentation_head" in name:
                    parameter.requires_grad_(False)

    def _coarse_trainable(self) -> bool:
        return any(parameter.requires_grad for parameter in self.coarse_model.parameters())

    def _warn_once(self, key: str, message: str) -> None:
        if key in self._stage3_warnings:
            return
        print(message)
        self._stage3_warnings.add(key)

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
            return coarse_out["seg_logits"].view(-1)
        if "seg_prob" in coarse_out:
            return torch.logit(coarse_out["seg_prob"].view(-1).clamp(1e-6, 1.0 - 1e-6))
        raise RuntimeError("Coarse model output must include seg_logits or seg_prob.")

    def _flatten_coarse_outputs(self, coarse_out: dict[str, Tensor]) -> dict[str, Tensor]:
        if "coarse_centers" not in coarse_out:
            raise RuntimeError("Coarse model output is missing coarse_centers.")
        if "coarse_confidence" not in coarse_out:
            raise RuntimeError("Coarse model output is missing coarse_confidence.")

        centers = coarse_out["coarse_centers"]
        confidence = coarse_out["coarse_confidence"]
        features = coarse_out.get("coarse_features")

        if centers.ndim == 3:
            batch_size, num_candidates, _ = centers.shape
            candidate_batch = torch.arange(
                batch_size,
                device=centers.device,
                dtype=torch.long,
            ).repeat_interleave(num_candidates)
            centers = centers.reshape(batch_size * num_candidates, 3)
            confidence = confidence.reshape(batch_size * num_candidates)
            if features is not None:
                features = features.reshape(batch_size * num_candidates, features.size(-1))
            if "coarse_mask" in coarse_out:
                mask = coarse_out["coarse_mask"].reshape(-1).bool()
                centers = centers[mask]
                confidence = confidence[mask]
                candidate_batch = candidate_batch[mask]
                if features is not None:
                    features = features[mask]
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
            candidate_batch = coarse_out[batch_key].view(-1).long()
            if features is not None and features.ndim != 2:
                raise RuntimeError(
                    "Flat coarse_centers require flat coarse_features if provided."
                )
        else:
            raise RuntimeError(f"Unsupported coarse_centers shape: {centers.shape}")

        confidence_logits = self._coarse_confidence_to_logits(
            coarse_out=coarse_out,
            confidence=confidence,
        )
        result = {
            "seg_logits": self._coarse_segmentation_logits(coarse_out),
            "centers": centers,
            "confidence": confidence_logits,
            "batch": candidate_batch,
            "residue_features": coarse_out.get("residue_features"),
            "residue_pos": coarse_out.get("residue_pos"),
        }
        if features is not None:
            result["coarse_features"] = features
        return result

    def _zero_coarse_candidate_features(self, topk: dict[str, Tensor]) -> Tensor:
        return topk["centers"].new_zeros(
            topk["centers"].size(0),
            int(self._stage3_value("coarse_feature_dim", 128)),
        )

    def _zero_coarse_residue_features(self, batch: Any) -> Tensor:
        return batch.x_dict["atom"].new_zeros(
            batch.x_dict["atom"].size(0),
            int(self._stage3_value("coarse_residue_feature_dim", 128)),
        )

    def _pool_coarse_candidate_features(
        self,
        batch: Any,
        coarse: dict[str, Tensor],
        topk: dict[str, Tensor],
    ) -> Tensor | None:
        residue_features = coarse.get("residue_features")
        if residue_features is None:
            return None
        expected_dim = int(self._stage3_value("coarse_feature_dim", 128))
        if residue_features.size(-1) != expected_dim:
            self._warn_once(
                "coarse_feature_dim_mismatch",
                "[stage3] residue_features dimension does not match "
                f"stage3.coarse_feature_dim ({residue_features.size(-1)} vs "
                f"{expected_dim}); using zero candidate features.",
            )
            return None

        residue_pos = coarse.get("residue_pos")
        if residue_pos is None:
            residue_pos = batch.pos_dict["atom"]
        atom_batch = batch["atom"].batch.view(-1).long()
        crop_radius = float(self._stage3_value("crop_radius", 16.0))
        pooled = []

        for center, protein_idx in zip(topk["centers"], topk["batch"], strict=True):
            residue_idx = torch.where(atom_batch == protein_idx)[0]
            distances = torch.norm(residue_pos[residue_idx] - center, dim=-1)
            in_crop = distances <= crop_radius
            if in_crop.any():
                residue_idx = residue_idx[in_crop]
                distances = distances[in_crop]
            else:
                nearest = distances.argmin()
                residue_idx = residue_idx[nearest : nearest + 1]
                distances = distances[nearest : nearest + 1]

            weights = torch.softmax(-distances / max(crop_radius, 1e-6), dim=0)
            pooled.append((weights.unsqueeze(-1) * residue_features[residue_idx]).sum(dim=0))

        return torch.stack(pooled, dim=0)

    def _encode_stage3_candidate_features(
        self,
        batch: Any,
        coarse: dict[str, Tensor],
        topk: dict[str, Tensor],
        selected_features: Tensor,
    ) -> Tensor:
        if self.stage3_candidate_encoder is None:
            return selected_features

        residue_pos = coarse.get("residue_pos")
        if residue_pos is None:
            residue_pos = batch.pos_dict["atom"]
        atom_batch = batch["atom"].batch.view(-1).long()
        seg_prob = torch.sigmoid(coarse["seg_logits"].view(-1))
        crop_radius = float(self._stage3_value("crop_radius", 16.0))

        geometry_features = []
        for center, confidence_logit, protein_idx in zip(
            topk["centers"],
            topk["confidence"],
            topk["batch"],
            strict=True,
        ):
            residue_idx = torch.where(atom_batch == protein_idx)[0]
            pos_g = residue_pos[residue_idx]
            rel = center - pos_g.mean(dim=0)
            radius = rel.norm().unsqueeze(0) / max(crop_radius, 1e-6)
            distances = torch.norm(pos_g - center.view(1, 3), dim=-1)
            in_crop = distances <= crop_radius
            crop_count = in_crop.float().sum().view(1) / residue_idx.numel()
            if in_crop.any():
                local_seg = seg_prob[residue_idx[in_crop]].mean().view(1)
            else:
                local_seg = seg_prob[residue_idx[distances.argmin()]].view(1)
            geometry_features.append(
                torch.cat(
                    [
                        confidence_logit.view(1),
                        torch.sigmoid(confidence_logit).view(1),
                        rel / max(crop_radius, 1e-6),
                        radius,
                        crop_count,
                        local_seg,
                    ],
                    dim=0,
                )
            )

        candidate_context = torch.cat(
            [selected_features, torch.stack(geometry_features, dim=0)],
            dim=-1,
        )
        encoded = self.stage3_candidate_encoder(candidate_context)
        return selected_features + encoded

    def _prepare_stage3_fine_batch(
        self,
        batch: Any,
        coarse: dict[str, Tensor],
        topk: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        selected_features = topk.get("coarse_features")
        if bool(self._stage3_value("include_coarse_candidate_features", True)):
            if selected_features is None:
                selected_features = self._pool_coarse_candidate_features(
                    batch=batch,
                    coarse=coarse,
                    topk=topk,
                )
                if selected_features is not None:
                    self._warn_once(
                        "pooled_coarse_candidate_features",
                        "[stage3] coarse_features missing from coarse output; "
                        "using pooled residue_features as candidate features.",
                    )
                elif not self._warned_missing_coarse_features:
                    print(
                        "[stage3] coarse_features missing from coarse output; "
                        "using zero candidate features for virtual adapter."
                    )
                    self._warned_missing_coarse_features = True
                if selected_features is None:
                    selected_features = self._zero_coarse_candidate_features(topk)
            selected_features = self._encode_stage3_candidate_features(
                batch=batch,
                coarse=coarse,
                topk=topk,
                selected_features=selected_features,
            )
        else:
            selected_features = None

        residue_features = coarse.get("residue_features")
        if bool(self._stage3_value("include_coarse_residue_features", True)):
            if residue_features is None:
                if not self._warned_missing_residue_features:
                    print(
                        "[stage3] residue_features missing from coarse output; "
                        "using zero residue features for residue adapter."
                    )
                    self._warned_missing_residue_features = True
                residue_features = self._zero_coarse_residue_features(batch)
        else:
            residue_features = None

        crop_centers_detached = topk["centers"].detach()
        if crop_centers_detached.requires_grad:
            raise RuntimeError("Detached Stage-3 crop centers unexpectedly require grad.")

        fine_batch = build_stage3_fine_batch(
            batch=batch,
            crop_centers_detached=crop_centers_detached,
            pos_virtual=topk["centers"],
            candidate_batch=topk["batch"],
            coarse_confidence_logits=topk["confidence"],
            coarse_seg_logits=coarse["seg_logits"],
            coarse_residue_features=residue_features,
            selected_coarse_features=selected_features,
            crop_radius=float(self._stage3_value("crop_radius", 16.0)),
            include_coarse_seg_prob=bool(self._stage3_value("include_coarse_seg_prob", True)),
            include_coarse_residue_features=bool(
                self._stage3_value("include_coarse_residue_features", True)
            ),
        )

        expected_residue_dim = self.stage3_residue_adapter.in_features
        expected_virtual_dim = self.stage3_virtual_adapter.in_features
        if fine_batch["x_residue_raw"].size(-1) != expected_residue_dim:
            raise RuntimeError(
                "Stage-3 residue adapter input dimension mismatch: "
                f"got {fine_batch['x_residue_raw'].size(-1)}, expected "
                f"{expected_residue_dim}. Check stage3.raw_input_features and "
                "coarse_residue_feature_dim."
            )
        if fine_batch["x_virtual_raw"].size(-1) != expected_virtual_dim:
            raise RuntimeError(
                "Stage-3 virtual adapter input dimension mismatch: "
                f"got {fine_batch['x_virtual_raw'].size(-1)}, expected "
                f"{expected_virtual_dim}. Check stage3.coarse_feature_dim and "
                "include_coarse_candidate_features."
            )

        fine_batch["x_residue"] = self.stage3_residue_adapter(
            fine_batch["x_residue_raw"]
        )
        fine_batch["x_virtual"] = self.stage3_virtual_adapter(
            fine_batch["x_virtual_raw"]
        )
        return fine_batch

    def _stage3_safety_checks(
        self,
        topk: dict[str, Tensor],
        fine_batch: dict[str, Tensor],
    ) -> None:
        if not self.training:
            return
        if float(self._stage3_value("p_tf", 0.0)) != 0.0:
            raise RuntimeError("Stage 3 must use p_tf=0.0.")
        if self._coarse_trainable():
            if not topk["confidence"].requires_grad:
                self._warn_once(
                    "detached_topk_confidence",
                    "[stage3] selected coarse confidence is detached. This is "
                    "expected for non-differentiable coarse proposal extraction "
                    "such as clustering/NMS; coarse parameters will only receive "
                    "gradients from the explicit coarse losses.",
                )
            if not fine_batch["pos_virtual"].requires_grad:
                self._warn_once(
                    "detached_pos_virtual",
                    "[stage3] selected coarse centers are detached. This is expected "
                    "for non-differentiable coarse proposal extraction such as "
                    "clustering/NMS; fine losses will not backpropagate through the "
                    "proposal coordinates.",
                )
            if bool(self._stage3_value("include_coarse_residue_features", True)):
                if not fine_batch["x_residue"].requires_grad:
                    raise RuntimeError(
                        "Stage-3 adapted residue features do not require gradients."
                    )

    def forward(self, batch: Any) -> dict[str, Tensor]:
        _, outputs = self._shared_step(batch=batch, training=False)
        return outputs

    def _shared_step(
        self,
        batch: Any,
        training: bool,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        if "global_node" in batch.node_types:
            raise ValueError("Stage-3 coarse-to-fine requires residue-only input.")
        if float(self._stage3_value("p_tf", 0.0)) != 0.0:
            raise RuntimeError("Stage 3 must use predicted coarse proposals only: p_tf=0.0.")

        coarse_out = self.coarse_model(batch)
        coarse = self._flatten_coarse_outputs(coarse_out)

        coarse_losses = coarse_stage_loss_from_outputs(
            seg_logits=coarse["seg_logits"],
            coarse_centers=coarse["centers"],
            coarse_conf_logits=coarse["confidence"],
            coarse_batch=coarse["batch"],
            batch=batch,
            gamma=float(self._stage3_value("gamma", 4.0)),
            c0=float(self._stage3_value("c0", 0.001)),
        )

        top_k = int(self._stage3_value("top_k", 8))
        topk = select_topk_coarse_candidates_stage3(
            coarse_centers=coarse["centers"],
            coarse_confidence=coarse["confidence"],
            coarse_batch=coarse["batch"],
            top_k=top_k,
            coarse_features=coarse.get("coarse_features"),
        )
        batch_size = int(batch["atom"].batch.unique().numel())
        expected_topk = batch_size * top_k
        if topk["centers"].size(0) != expected_topk:
            raise RuntimeError(
                f"Expected batch_size * top_k = {expected_topk} Stage-3 candidates, "
                f"got {topk['centers'].size(0)}."
            )

        fine_batch = self._prepare_stage3_fine_batch(batch=batch, coarse=coarse, topk=topk)
        self._stage3_safety_checks(topk=topk, fine_batch=fine_batch)

        fine_model_out = self.backbone(
            x_residue=fine_batch["x_residue"],
            pos_residue=fine_batch["pos_residue"],
            x_virtual=fine_batch["x_virtual"],
            pos_virtual=fine_batch["pos_virtual"],
            edge_index_residue_residue=fine_batch["edge_index_residue_residue"],
            edge_index_residue_virtual=fine_batch["edge_index_residue_virtual"],
            edge_index_virtual_residue=fine_batch["edge_index_virtual_residue"],
            residue_batch=fine_batch["residue_to_virtual"],
            virtual_batch=torch.arange(
                fine_batch["pos_virtual"].size(0),
                device=fine_batch["pos_virtual"].device,
            ),
            virtual_slot_ids=fine_batch["candidate_slot_id"],
        )
        (
            seg_logits_f,
            pred_centers_f,
            virtual_features_f,
            conf_logits_f,
        ) = fine_model_out
        fine_batch.update(
            {
                "initial_centers": fine_model_out.initial_centers,
                "raw_refinement_delta": fine_model_out.raw_refinement_delta,
                "refinement_delta": fine_model_out.refinement_delta,
                "center_attention": fine_model_out.center_attention,
                "residual_gate": fine_model_out.residual_gate,
                "refinement_clip_mask": fine_model_out.refinement_clip_mask,
            }
        )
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
        conf_loss_f, conf_target_f = fine_confidence_loss(
            pred_centers=pred_centers_f,
            conf_logits=conf_logits_f,
            pred_batch=fine_batch["virtual_to_protein_batch"],
            gt_centers=fine_batch["gt_centers"],
            gt_batch=fine_batch["gt_center_batch"],
            gamma=float(self._stage3_value("gamma", 4.0)),
            c0=float(self._stage3_value("c0", 0.001)),
        )

        rank_loss, rank_target, fine_min_dist_per_pred = fine_to_coarse_ranking_loss(
            refined_centers=pred_centers_f,
            selected_coarse_conf_logits=topk["confidence"],
            pred_batch=fine_batch["virtual_to_protein_batch"],
            gt_centers=fine_batch["gt_centers"],
            gt_batch=fine_batch["gt_center_batch"],
            tau=float(self._stage3_value("rank_tau", 4.0)),
            mode=str(self._stage3_value("rank_target_mode", "exp")),
            threshold=float(self._stage3_value("rank_threshold", 4.0)),
        )

        loss = (
            float(self._stage3_value("lambda_seg_c", 1.0)) * coarse_losses["seg_loss_c"]
            + float(self._stage3_value("lambda_dist_c", 1.0)) * coarse_losses["dist_loss_c"]
            + float(self._stage3_value("lambda_conf_c", 1.0)) * coarse_losses["conf_loss_c"]
            + float(self._stage3_value("lambda_seg_f", 1.0)) * seg_loss_f
            + float(self._stage3_value("lambda_dist_f", 1.0)) * dist_loss_f
            + float(self._stage3_value("lambda_conf_f", 1.0)) * conf_loss_f
            + float(self._stage3_value("lambda_rank", 0.1)) * rank_loss
        )
        if not torch.isfinite(loss):
            raise RuntimeError("Stage-3 loss is not finite.")

        coarse_topk_min_dist = pred_to_gt_min_distance_per_prediction(
            pred_centers=topk["centers"].detach(),
            pred_batch=topk["batch"],
            gt_centers=fine_batch["gt_centers"],
            gt_batch=fine_batch["gt_center_batch"],
        )
        refine_improvement = (
            coarse_topk_min_dist - fine_min_dist_per_pred.detach()
        ).mean()
        fine_min_dist = pred_to_gt_min_dist_mean(
            pred_centers=pred_centers_f.detach(),
            pred_batch=fine_batch["virtual_to_protein_batch"],
            gt_centers=fine_batch["gt_centers"],
            gt_batch=fine_batch["gt_center_batch"],
        )

        loss_dict = {
            "loss": loss,
            "seg_loss_c": coarse_losses["seg_loss_c"],
            "dist_loss_c": coarse_losses["dist_loss_c"],
            "conf_loss_c": coarse_losses["conf_loss_c"],
            "seg_loss_f": seg_loss_f,
            "dist_loss_f": dist_loss_f,
            "conf_loss_f": conf_loss_f,
            "f2c_rank_loss": rank_loss,
            "fine_pred_to_gt_min_dist_mean": fine_min_dist,
            "coarse_topk_mean_conf": torch.sigmoid(topk["confidence"]).mean(),
            "rank_target_mean": rank_target.mean(),
            "rank_target_std": rank_target.std(unbiased=False),
            "stage3_p_tf": pred_centers_f.new_tensor(0.0),
            "refine_improvement_mean": refine_improvement,
        }
        outputs = {
            "coarse_out": coarse_out,
            "coarse": coarse,
            "topk": topk,
            "fine_batch": fine_batch,
            "seg_logits_f": seg_logits_f,
            "merged_seg_prob": merged_seg_prob,
            "covered_mask": covered_mask,
            "pred_centers_f": pred_centers_f,
            "virtual_features_f": virtual_features_f,
            "conf_logits_f": conf_logits_f,
            "conf_prob_f": torch.sigmoid(conf_logits_f),
            "conf_target_f": conf_target_f,
            "rank_target": rank_target,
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
        conf_prob = outputs["conf_prob_f"].view(-1)
        pred_batch = fine_batch["virtual_to_protein_batch"]
        topk = outputs["topk"]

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
        self.val_coarse_dcc_ranked(
            coords_global_nodes=topk["centers"],
            coords_bindingsites=fine_batch["gt_centers"],
            batch_global_nodes=topk["batch"],
            batch_bindingsites=fine_batch["gt_center_batch"],
            global_node_confidence=torch.sigmoid(topk["confidence"]),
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
            self.val_coarse_dca_ranked(
                coords_global_nodes=topk["centers"],
                coords_ligands=batch["ligand"].ligand_coords,
                ligand_ids=batch["ligand"].ligand_ids,
                batch_global_nodes=topk["batch"],
                batch_ligands=batch["ligand"].ligand_coords_batch,
                global_node_confidence=torch.sigmoid(topk["confidence"]),
            )

        self.log("val/dcc", self.val_dcc, on_step=False, on_epoch=True)
        self.log("val/dcc_ranked", self.val_dcc_ranked, on_step=False, on_epoch=True)
        self.log("val/dca", self.val_dca, on_step=False, on_epoch=True)
        self.log("val/dca_ranked", self.val_dca_ranked, on_step=False, on_epoch=True)
        self.log(
            "val/coarse_dcc_ranked",
            self.val_coarse_dcc_ranked,
            on_step=False,
            on_epoch=True,
        )
        self.log(
            "val/coarse_dca_ranked",
            self.val_coarse_dca_ranked,
            on_step=False,
            on_epoch=True,
        )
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

    def on_after_backward(self) -> None:
        if not bool(self._stage3_value("debug_gradient_flow", False)):
            return
        coarse_grad = any(
            parameter.grad is not None
            and torch.isfinite(parameter.grad).all()
            and parameter.grad.abs().sum() > 0
            for parameter in self.coarse_model.parameters()
            if parameter.requires_grad
        )
        adapter_grad = any(
            parameter.grad is not None
            and torch.isfinite(parameter.grad).all()
            and parameter.grad.abs().sum() > 0
            for parameter in self.stage3_residue_adapter.parameters()
        )
        print(
            "[stage3] gradient_flow "
            f"coarse_trainable_grad={coarse_grad} adapter_grad={adapter_grad}"
        )

    def configure_optimizers(self) -> dict[str, Any]:
        param_groups = []
        coarse_params = [
            parameter
            for parameter in self.coarse_model.parameters()
            if parameter.requires_grad
        ]
        fine_params = [
            parameter for parameter in self.backbone.parameters() if parameter.requires_grad
        ]
        adapter_params = [
            parameter
            for module in (
                self.stage3_residue_adapter,
                self.stage3_virtual_adapter,
                self.stage3_candidate_encoder,
            )
            if module is not None
            for parameter in module.parameters()
            if parameter.requires_grad
        ]

        if coarse_params:
            param_groups.append(
                {
                    "params": coarse_params,
                    "lr": self._lr_value("coarse_lr", 1e-5),
                    "name": "coarse",
                }
            )
        if fine_params:
            param_groups.append(
                {
                    "params": fine_params,
                    "lr": self._lr_value("fine_lr", 1e-4),
                    "name": "fine",
                }
            )
        if adapter_params:
            param_groups.append(
                {
                    "params": adapter_params,
                    "lr": self._lr_value("adapter_lr", 1e-4),
                    "name": "stage3_adapters",
                }
            )
        if not param_groups:
            raise RuntimeError("Stage-3 optimizer received no trainable parameters.")

        optimizer = instantiate(self.hparams.optimizer)(params=param_groups)
        if hasattr(self.hparams, "scheduler") and self.hparams.scheduler is not None:
            scheduler = instantiate(self.hparams.scheduler)(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": self.hparams.monitor,
                    "interval": self.hparams.interval,
                    "frequency": (
                        self.hparams.frequency
                        if hasattr(self.hparams, "frequency")
                        else 1
                    ),
                },
            }
        return {"optimizer": optimizer}
