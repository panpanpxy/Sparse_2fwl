from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn

from src.modules.fine_stage_losses import merge_local_segmentation_by_max
from src.modules.fine_stage_sampling import build_fine_stage_batch
from src.modules.metrics import cal_unique_lig_index
from src.wrappers.coarse_to_fine_fine import FineStageSparse2FWLWrapper


def _torch_load_checkpoint(path: str | Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _normalize_state_dict_keys(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    if all(key.startswith("module.") for key in state_dict):
        return {key.removeprefix("module."): value for key, value in state_dict.items()}
    if all(key.startswith("model.") for key in state_dict):
        return {key.removeprefix("model."): value for key, value in state_dict.items()}
    return state_dict


def freeze_eval_module(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def load_stage2_wrapper(
    model_cfg: DictConfig,
    coarse_ckpt_path: str | Path,
    fine_ckpt_path: str | Path,
    device: torch.device,
) -> FineStageSparse2FWLWrapper:
    cfg = OmegaConf.create(OmegaConf.to_container(model_cfg, resolve=True))
    cfg.coarse_ckpt_path = str(coarse_ckpt_path)
    wrapper: FineStageSparse2FWLWrapper = instantiate(cfg)

    checkpoint = _torch_load_checkpoint(fine_ckpt_path)
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = _normalize_state_dict_keys(state_dict)
    missing, unexpected = wrapper.load_state_dict(state_dict, strict=False)
    loaded_backbone = any(key.startswith("backbone.") for key in state_dict)
    if not loaded_backbone:
        raise RuntimeError(
            "fine_ckpt_path did not contain FineStageSparse2FWLWrapper backbone "
            "weights. Expected state_dict keys starting with 'backbone.'."
        )
    critical_missing = [key for key in missing if key.startswith("backbone.")]
    if critical_missing:
        raise RuntimeError(
            "Fine checkpoint is missing fine Sparse2FWL backbone parameters: "
            + ", ".join(critical_missing[:10])
        )
    if unexpected:
        print(
            "[eval_fine_stage] Ignoring unexpected checkpoint keys: "
            + ", ".join(unexpected[:10])
        )

    freeze_eval_module(wrapper)
    freeze_eval_module(wrapper.coarse_model)
    freeze_eval_module(wrapper.backbone)
    return wrapper.to(device)


def select_topk_coarse_candidates_strict(
    coarse_centers: Tensor,
    coarse_confidence: Tensor,
    coarse_batch: Tensor,
    top_k: int,
) -> dict[str, Tensor]:
    """Select exactly top_k coarse candidates per protein by sigmoid confidence.

    Clustered coarse models may emit fewer than top_k valid candidates after their
    mask is applied. In that case, keep all available candidates and repeat the
    highest-confidence one so the fine-stage pipeline still evaluates a fixed
    number of crops per protein.
    """
    if coarse_centers.ndim != 2 or coarse_centers.size(-1) != 3:
        raise ValueError(f"coarse_centers must be [N, 3], got {coarse_centers.shape}")

    coarse_confidence = coarse_confidence.view(-1)
    coarse_batch = coarse_batch.view(-1).long()
    confidence_prob = torch.sigmoid(coarse_confidence)

    centers_out = []
    confidence_out = []
    batch_out = []
    index_out = []
    for protein_idx in coarse_batch.unique(sorted=True):
        idx = torch.where(coarse_batch == protein_idx)[0]
        if idx.numel() == 0:
            raise RuntimeError(
                "Stage-2 evaluation has no coarse candidates for protein batch "
                f"index {int(protein_idx.item())}."
            )
        available = min(top_k, int(idx.numel()))
        order = torch.argsort(confidence_prob[idx], descending=True)[:available]
        selected = idx[order]
        if available < top_k:
            selected = torch.cat(
                [
                    selected,
                    selected[:1].expand(top_k - available),
                ],
                dim=0,
            )
        centers_out.append(coarse_centers[selected])
        confidence_out.append(coarse_confidence[selected])
        batch_out.append(coarse_batch[selected])
        index_out.append(selected)

    if not centers_out:
        raise RuntimeError("No coarse candidates were available for Stage-2 evaluation.")

    return {
        "centers": torch.cat(centers_out, dim=0),
        "confidence": torch.cat(confidence_out, dim=0),
        "batch": torch.cat(batch_out, dim=0),
        "indices": torch.cat(index_out, dim=0),
    }


def _protein_names(batch: Any) -> list[str]:
    names = getattr(batch, "protein_name", None)
    if names is None:
        names = batch["protein_name"]
    if isinstance(names, str):
        return [names]
    return [str(name) for name in names]


def _make_oracle_topk(
    batch: Any,
    top_k: int,
) -> dict[str, Tensor]:
    gt_centers = batch["atom"].bindingsite_center
    gt_batch = batch["atom"]["bindingsite_center_batch"].view(-1).long()
    centers = []
    confidence = []
    batch_ids = []
    indices = []
    cursor = 0
    for protein_idx in batch["atom"].batch.unique(sorted=True):
        gt_idx = torch.where(gt_batch == protein_idx)[0]
        if gt_idx.numel() == 0:
            raise RuntimeError(
                "oracle_gt_crop mode requires GT centers for every protein."
            )
        repeat = torch.arange(top_k, device=gt_centers.device) % gt_idx.numel()
        selected = gt_idx[repeat]
        centers.append(gt_centers[selected])
        confidence.append(gt_centers.new_full((top_k,), 20.0))
        batch_ids.append(torch.full((top_k,), int(protein_idx.item()), device=gt_centers.device, dtype=torch.long))
        indices.append(torch.arange(cursor, cursor + top_k, device=gt_centers.device))
        cursor += top_k
    return {
        "centers": torch.cat(centers, dim=0),
        "confidence": torch.cat(confidence, dim=0),
        "batch": torch.cat(batch_ids, dim=0),
        "indices": torch.cat(indices, dim=0),
    }


def _ligand_site_index(batch: Any) -> Tensor:
    required = ["ligand_coords", "ligand_ids"]
    for name in required:
        if not hasattr(batch["ligand"], name):
            raise RuntimeError(
                "Strict DCA requires batch['ligand']." + name + " to be present."
            )
    if not hasattr(batch["ligand"], "ligand_coords_batch"):
        raise RuntimeError(
            "Strict DCA requires batch['ligand'].ligand_coords_batch. Ensure "
            "follow_batch includes ligand_coords."
        )
    return cal_unique_lig_index(
        batch["ligand"].ligand_ids.view(-1),
        batch["ligand"].ligand_coords_batch.view(-1),
    )


@dataclass
class FineStageBatchResult:
    protein_names: list[str]
    coarse_centers: Tensor
    coarse_scores: Tensor
    coarse_batch: Tensor
    fine_centers: Tensor
    fine_scores: Tensor
    fine_batch: dict[str, Tensor] | None
    seg_logits_f: Tensor | None
    merged_seg_prob: Tensor | None
    covered_mask: Tensor | None
    gt_centers: Tensor
    gt_batch: Tensor
    ligand_atom_pos: Tensor | None
    ligand_atom_batch: Tensor | None
    ligand_atom_site_index: Tensor | None
    crop_counts: Tensor | None
    z0: Tensor


def run_fine_stage_batch(
    wrapper: FineStageSparse2FWLWrapper,
    batch: Any,
    eval_cfg: DictConfig,
) -> FineStageBatchResult:
    mode = str(eval_cfg.mode)
    top_k = int(eval_cfg.top_k)
    p_tf = float(eval_cfg.p_tf)
    assert p_tf == 0.0, "Stage-2 evaluation must use p_TF = 0."

    with torch.no_grad():
        coarse_out = wrapper._run_coarse_model(batch)
        coarse = wrapper._flatten_coarse_outputs(coarse_out)

        if mode == "oracle_gt_crop":
            topk = _make_oracle_topk(batch=batch, top_k=top_k)
        else:
            topk = select_topk_coarse_candidates_strict(
                coarse_centers=coarse["centers"],
                coarse_confidence=coarse["confidence"],
                coarse_batch=coarse["batch"],
                top_k=top_k,
            )

        z0 = topk["centers"].detach()
        if mode == "pipeline":
            assert torch.equal(z0, topk["centers"].detach())

        coarse_scores = torch.sigmoid(topk["confidence"]).view(-1)
        gt_centers = batch["atom"].bindingsite_center
        gt_batch = batch["atom"]["bindingsite_center_batch"].view(-1).long()

        ligand_site_index = None
        ligand_pos = None
        ligand_batch = None
        if bool(eval_cfg.strict_dca):
            ligand_site_index = _ligand_site_index(batch)
            ligand_pos = batch["ligand"].ligand_coords
            ligand_batch = batch["ligand"].ligand_coords_batch.view(-1).long()

        if mode == "coarse_only":
            return FineStageBatchResult(
                protein_names=_protein_names(batch),
                coarse_centers=topk["centers"],
                coarse_scores=coarse_scores,
                coarse_batch=topk["batch"],
                fine_centers=topk["centers"],
                fine_scores=coarse_scores,
                fine_batch=None,
                seg_logits_f=None,
                merged_seg_prob=None,
                covered_mask=None,
                gt_centers=gt_centers,
                gt_batch=gt_batch,
                ligand_atom_pos=ligand_pos,
                ligand_atom_batch=ligand_batch,
                ligand_atom_site_index=ligand_site_index,
                crop_counts=None,
                z0=z0,
            )

        fine_batch = build_fine_stage_batch(
            batch=batch,
            z0=z0,
            candidate_batch=topk["batch"],
            coarse_confidence=topk["confidence"],
            coarse_seg_logits=coarse["seg_logits"],
            crop_radius=float(eval_cfg.crop_radius),
            include_coarse_seg_prob=bool(eval_cfg.include_coarse_seg_prob),
        )
        if mode == "pipeline":
            assert torch.equal(fine_batch["pos_virtual"], z0)
        assert fine_batch["pos_virtual"].shape == z0.shape

        seg_logits_f, pred_centers_f, _, conf_logits_f = wrapper.backbone(
            x_residue=fine_batch["x_residue"],
            pos_residue=fine_batch["pos_residue"],
            x_virtual=fine_batch["x_virtual"],
            pos_virtual=fine_batch["pos_virtual"],
            edge_index_residue_residue=fine_batch["edge_index_residue_residue"],
            edge_index_residue_virtual=fine_batch["edge_index_residue_virtual"],
            edge_index_virtual_residue=fine_batch["edge_index_virtual_residue"],
        )
        assert pred_centers_f.shape == fine_batch["pos_virtual"].shape
        fine_scores = torch.sigmoid(conf_logits_f.view(-1))

        if not torch.isfinite(pred_centers_f).all():
            raise RuntimeError("Fine predicted centers contain non-finite values.")
        if not torch.isfinite(fine_scores).all():
            raise RuntimeError("Fine confidence values contain non-finite values.")

        _, merged_seg_prob, covered_mask = merge_local_segmentation_by_max(
            local_logits=seg_logits_f,
            local_to_global_residue=fine_batch["local_to_global_residue"],
            num_global_residues=batch["atom"].y.numel(),
        )
        crop_counts = torch.bincount(
            fine_batch["residue_to_virtual"].view(-1).long(),
            minlength=z0.size(0),
        )

        return FineStageBatchResult(
            protein_names=_protein_names(batch),
            coarse_centers=topk["centers"],
            coarse_scores=coarse_scores,
            coarse_batch=topk["batch"],
            fine_centers=pred_centers_f,
            fine_scores=fine_scores,
            fine_batch=fine_batch,
            seg_logits_f=seg_logits_f,
            merged_seg_prob=merged_seg_prob,
            covered_mask=covered_mask,
            gt_centers=gt_centers,
            gt_batch=gt_batch,
            ligand_atom_pos=ligand_pos,
            ligand_atom_batch=ligand_batch,
            ligand_atom_site_index=ligand_site_index,
            crop_counts=crop_counts,
            z0=z0,
        )
