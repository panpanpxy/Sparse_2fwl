from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import hydra
import rootutils
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from torch.nn import functional as F
from tqdm.auto import tqdm

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.modules.fine_stage_eval import (  # noqa: E402
    FineStageBatchResult,
    load_stage2_wrapper,
    run_fine_stage_batch,
)
from src.modules.fine_stage_metrics import (  # noqa: E402
    TopN,
    _ligand_site_groups,
    dca_success_by_topn,
    dcc_success_by_topn,
    finalize_metric_totals,
    merge_metric_totals,
    new_metric_totals,
    per_site_dcc_dca_rows,
)
from src.utils import (  # noqa: E402
    RankedLogger,
    extras,
    load_ckpt_path,
    load_run_config_from_wb,
    merge_config_section,
)

log = RankedLogger(__name__, rank_zero_only=True)


def _topn_label(topn: TopN) -> str:
    return f"top{topn}" if topn != "M" else "topM"


def _threshold_key(threshold: float) -> str:
    value = float(threshold)
    return f"{int(value)}A" if value.is_integer() else f"{value:g}A"


def _dataloader_items(datamodule: Any, split: str):
    if split == "val":
        return [("valid", datamodule.val_dataloader())]
    if split != "test":
        raise ValueError(f"Unsupported eval.split={split!r}; use 'test' or 'val'.")

    loaders = datamodule.test_dataloader()
    if not isinstance(loaders, (list, tuple)):
        return [("test", loaders)]
    if hasattr(datamodule, "test_dataloader_indices"):
        mapping = datamodule.test_dataloader_indices
        return [(name, loaders[index]) for name, index in mapping.items()]
    if len(loaders) == 2:
        return [
            ("coach420", loaders[0]),
            ("holo4k", loaders[1]),
        ]
    if len(loaders) == 3:
        return [
            ("coach420", loaders[0]),
            ("holo4k", loaders[1]),
            ("pdbbind2020", loaders[2]),
        ]
    return [(f"test_{idx}", loader) for idx, loader in enumerate(loaders)]


def _task_override_keys() -> set[str]:
    keys: set[str] = set()
    for override in HydraConfig.get().overrides.task:
        normalized = override.lstrip("+~")
        key = normalized.split("=", 1)[0]
        keys.add(key)
    return keys


def _get_by_dotted_key(cfg: DictConfig, dotted_key: str) -> Any:
    value: Any = cfg
    for part in dotted_key.split("."):
        value = value[part]
    return value


def _set_by_dotted_key(cfg: DictConfig, dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    node: Any = cfg
    for part in parts[:-1]:
        if part not in node or node[part] is None:
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def _apply_explicit_data_overrides(
    cfg: DictConfig,
    current_data: DictConfig,
    override_keys: set[str],
) -> None:
    for key in sorted(override_keys):
        if key == "data":
            cfg.data = current_data
            return
        if not key.startswith("data."):
            continue
        try:
            value = _get_by_dotted_key(current_data, key.removeprefix("data."))
        except Exception:
            continue
        _set_by_dotted_key(cfg.data, key.removeprefix("data."), value)


def _restore_from_wandb_run(cfg: DictConfig) -> None:
    if not cfg.get("wandb_run_id"):
        return

    if not cfg.get("wandb_entity") or not cfg.get("wandb_project"):
        raise ValueError(
            "wandb_run_id was provided, so wandb_entity and wandb_project are required."
        )

    override_keys = _task_override_keys()
    cfg_wandb = load_run_config_from_wb(
        entity=str(cfg.wandb_entity),
        project=str(cfg.wandb_project),
        run_id=str(cfg.wandb_run_id),
    )

    if bool(cfg.get("merge_wandb_model", True)) and cfg_wandb.get("model") is not None:
        merge_config_section(cfg, cfg_wandb, "model")

    if bool(cfg.get("merge_wandb_data", True)) and cfg_wandb.get("data") is not None:
        current_data = OmegaConf.create(OmegaConf.to_container(cfg.data, resolve=False))
        eval_data_target = current_data.get("_target_")
        cfg.data = OmegaConf.create(OmegaConf.to_container(cfg_wandb.data, resolve=False))
        _apply_explicit_data_overrides(cfg, current_data, override_keys)
        if (
            eval_data_target is not None
            and "data" not in override_keys
            and "data._target_" not in override_keys
        ):
            cfg.data._target_ = eval_data_target
        cfg.data.batch_size = cfg.eval.batch_size
        cfg.data.shuffle = False

    if "fine_ckpt_path" not in override_keys:
        try:
            cfg.fine_ckpt_path = load_ckpt_path(
                ckpt_dir=str(cfg_wandb.callbacks.model_checkpoint.dirpath),
                last=bool(cfg.ckpt_last),
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not infer fine_ckpt_path from the W&B run config. "
                "Pass fine_ckpt_path=/path/to/fine.ckpt explicitly."
            ) from exc

    if "coarse_ckpt_path" not in override_keys and cfg.model.get("coarse_ckpt_path"):
        cfg.coarse_ckpt_path = cfg.model.coarse_ckpt_path

    cfg.model.coarse_ckpt_path = cfg.coarse_ckpt_path


def _prediction_rows(
    centers: torch.Tensor,
    scores: torch.Tensor,
    pred_batch: torch.Tensor,
    protein_names: list[str],
    dataset_name: str,
    source: str,
) -> list[dict[str, float | int | str]]:
    rows = []
    for protein_idx in pred_batch.unique(sorted=True):
        protein_int = int(protein_idx.item())
        idx = torch.where(pred_batch == protein_idx)[0]
        order = torch.argsort(scores[idx].view(-1), descending=True)
        selected = idx[order]
        for rank, pred_idx in enumerate(selected.tolist(), start=1):
            coord = centers[pred_idx].detach().cpu()
            rows.append(
                {
                    "protein_id": protein_names[protein_int],
                    "dataset_name": dataset_name,
                    "rank": rank,
                    "pred_x": float(coord[0]),
                    "pred_y": float(coord[1]),
                    "pred_z": float(coord[2]),
                    "confidence": float(scores[pred_idx].detach().cpu()),
                    "source": source,
                }
            )
    return rows


def _nearest_gt_distances(
    pred_centers: torch.Tensor,
    pred_batch: torch.Tensor,
    gt_centers: torch.Tensor,
    gt_batch: torch.Tensor,
) -> torch.Tensor:
    values = []
    for protein_idx in pred_batch.unique(sorted=True):
        pred_idx = torch.where(pred_batch == protein_idx)[0]
        gt_idx = torch.where(gt_batch == protein_idx)[0]
        if pred_idx.numel() == 0 or gt_idx.numel() == 0:
            continue
        values.append(torch.cdist(pred_centers[pred_idx].float(), gt_centers[gt_idx].float()).min(dim=1).values)
    if not values:
        return pred_centers.new_empty(0)
    return torch.cat(values, dim=0)


def _gt_crop_coverage(
    z0: torch.Tensor,
    candidate_batch: torch.Tensor,
    gt_centers: torch.Tensor,
    gt_batch: torch.Tensor,
    crop_radius: float,
) -> tuple[int, int]:
    covered = 0
    total = 0
    for protein_idx in gt_batch.unique(sorted=True):
        gt_idx = torch.where(gt_batch == protein_idx)[0]
        pred_idx = torch.where(candidate_batch == protein_idx)[0]
        total += int(gt_idx.numel())
        if pred_idx.numel() == 0:
            continue
        dists = torch.cdist(gt_centers[gt_idx].float(), z0[pred_idx].float())
        covered += int((dists.min(dim=1).values <= crop_radius).sum().item())
    return covered, total


def _safe_mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def _safe_min(values: list[float]) -> float:
    return float(min(values)) if values else float("nan")


def _safe_max(values: list[float]) -> float:
    return float(max(values)) if values else float("nan")


def _spearman_optional(x: list[float], y: list[float]) -> float | None:
    try:
        from scipy.stats import spearmanr
    except Exception:
        log.warning("scipy is not available; skipping spearman_conf_vs_negative_dist.")
        return None
    if len(x) < 2:
        return None
    corr = spearmanr(x, y).correlation
    if corr is None or math.isnan(float(corr)):
        return None
    return float(corr)


class EvalAccumulator:
    def __init__(
        self,
        thresholds: list[float],
        topn_values: list[TopN],
        legacy_rank_offsets: list[int] | None = None,
    ):
        self.thresholds = thresholds
        self.topn_values = topn_values
        self.legacy_rank_offsets = legacy_rank_offsets or []
        self.dcc = defaultdict(new_metric_totals)
        self.dca = defaultdict(new_metric_totals)
        self.legacy_rank_sums = defaultdict(float)
        self.legacy_rank_counts = defaultdict(int)
        self.rows_predictions: list[dict[str, Any]] = []
        self.rows_sites: list[dict[str, Any]] = []
        self.seg_bce_sum = 0.0
        self.seg_count = 0
        self.seg_intersection = 0.0
        self.seg_prob_sum = 0.0
        self.seg_target_sum = 0.0
        self.seg_tp = 0
        self.seg_fp = 0
        self.seg_fn = 0
        self.covered_residues = 0
        self.total_residues = 0
        self.covered_positive = 0
        self.total_positive = 0
        self.fine_conf = []
        self.top1_conf = []
        self.top1_nearest = []
        self.conf_for_spearman = []
        self.neg_dist_for_spearman = []
        self.fine_nearest = []
        self.coarse_nearest = []
        self.crop_counts = []
        self.crop_gt_covered = 0
        self.crop_gt_total = 0

    def add_metrics(
        self,
        source: str,
        centers: torch.Tensor,
        scores: torch.Tensor,
        pred_batch: torch.Tensor,
        result: FineStageBatchResult,
    ) -> None:
        for topn in self.topn_values:
            label = _topn_label(topn)
            dcc = dcc_success_by_topn(
                pred_centers=centers,
                pred_scores=scores,
                pred_batch=pred_batch,
                gt_centers=result.gt_centers,
                gt_batch=result.gt_batch,
                topn=topn,
                thresholds=self.thresholds,
            )
            merge_metric_totals(self.dcc[(source, label)], dcc)

            if (
                result.ligand_atom_pos is not None
                and result.ligand_atom_batch is not None
                and result.ligand_atom_site_index is not None
            ):
                dca = dca_success_by_topn(
                    pred_centers=centers,
                    pred_scores=scores,
                    pred_batch=pred_batch,
                    gt_centers=result.gt_centers,
                    gt_batch=result.gt_batch,
                    ligand_atom_pos=result.ligand_atom_pos,
                    ligand_atom_batch=result.ligand_atom_batch,
                    ligand_atom_site_index=result.ligand_atom_site_index,
                    topn=topn,
                    thresholds=self.thresholds,
                )
                merge_metric_totals(self.dca[(source, label)], dca)

        self.add_legacy_rank_metrics(
            source=source,
            centers=centers,
            scores=scores,
            pred_batch=pred_batch,
            result=result,
        )

    def add_legacy_rank_metrics(
        self,
        source: str,
        centers: torch.Tensor,
        scores: torch.Tensor,
        pred_batch: torch.Tensor,
        result: FineStageBatchResult,
        threshold: float = 4.0,
    ) -> None:
        if not self.legacy_rank_offsets:
            return

        centers = centers.detach()
        scores = scores.detach().view(-1)
        pred_batch = pred_batch.detach().view(-1).long()
        gt_centers = result.gt_centers.detach()
        gt_batch = result.gt_batch.detach().view(-1).long()

        ligand_available = (
            result.ligand_atom_pos is not None
            and result.ligand_atom_batch is not None
            and result.ligand_atom_site_index is not None
        )

        for protein_idx in gt_batch.unique(sorted=True):
            gt_idx = torch.where(gt_batch == protein_idx)[0]
            pred_idx = torch.where(pred_batch == protein_idx)[0]
            if gt_idx.numel() == 0:
                continue

            num_sites = int(gt_idx.numel())
            if pred_idx.numel() == 0:
                for offset in self.legacy_rank_offsets:
                    self.legacy_rank_counts[(source, "dcc", offset)] += 1
                    if ligand_available:
                        self.legacy_rank_counts[(source, "dca", offset)] += 1
                continue

            order = torch.argsort(scores[pred_idx].view(-1), descending=True)
            ranked_pred_idx = pred_idx[order]
            ligand_groups = None
            if ligand_available:
                ligand_groups = [
                    group.detach().float()
                    for group in _ligand_site_groups(
                        ligand_atom_pos=result.ligand_atom_pos,
                        ligand_atom_batch=result.ligand_atom_batch,
                        ligand_atom_site_index=result.ligand_atom_site_index,
                        protein_idx=protein_idx,
                    )
                ]

            for offset in self.legacy_rank_offsets:
                keep = min(num_sites + int(offset), int(ranked_pred_idx.numel()))
                selected_idx = ranked_pred_idx[:keep]

                if keep == 0:
                    dcc_ratio = 0.0
                else:
                    dists = torch.cdist(gt_centers[gt_idx].float(), centers[selected_idx].float())
                    dcc_ratio = round(float((dists.min(dim=1).values <= threshold).float().mean().item()), 2)
                self.legacy_rank_sums[(source, "dcc", offset)] += dcc_ratio
                self.legacy_rank_counts[(source, "dcc", offset)] += 1

                if ligand_groups is None or len(ligand_groups) != num_sites:
                    continue
                if keep == 0:
                    dca_ratio = 0.0
                else:
                    selected = centers[selected_idx].float()
                    successes = 0
                    for ligand_atoms in ligand_groups:
                        dists = torch.norm(ligand_atoms[:, None, :] - selected[None, :, :], dim=-1)
                        successes += int(bool((dists <= threshold).any()))
                    dca_ratio = round(successes / max(num_sites, 1), 2)
                self.legacy_rank_sums[(source, "dca", offset)] += dca_ratio
                self.legacy_rank_counts[(source, "dca", offset)] += 1

    def add_batch(
        self,
        result: FineStageBatchResult,
        dataset_name: str,
        official_source: str,
        crop_radius: float,
        store_rows: bool = True,
    ) -> None:
        self.add_metrics(
            "coarse",
            result.coarse_centers,
            result.coarse_scores,
            result.coarse_batch,
            result,
        )
        self.add_metrics(
            "fine",
            result.fine_centers,
            result.fine_scores,
            result.fine_batch["virtual_to_protein_batch"] if result.fine_batch else result.coarse_batch,
            result,
        )

        fine_batch = result.fine_batch
        fine_pred_batch = (
            fine_batch["virtual_to_protein_batch"] if fine_batch else result.coarse_batch
        )
        if store_rows:
            self.rows_predictions.extend(
                _prediction_rows(
                    result.coarse_centers,
                    result.coarse_scores,
                    result.coarse_batch,
                    result.protein_names,
                    dataset_name,
                    "coarse",
                )
            )
            self.rows_predictions.extend(
                _prediction_rows(
                    result.fine_centers,
                    result.fine_scores,
                    fine_pred_batch,
                    result.protein_names,
                    dataset_name,
                    official_source,
                )
            )

            if official_source == "fine":
                rows = per_site_dcc_dca_rows(
                    pred_centers=result.fine_centers,
                    pred_scores=result.fine_scores,
                    pred_batch=fine_pred_batch,
                    gt_centers=result.gt_centers,
                    gt_batch=result.gt_batch,
                    protein_names=result.protein_names,
                    dataset_name=dataset_name,
                    topn_values=self.topn_values,
                    ligand_atom_pos=result.ligand_atom_pos,
                    ligand_atom_batch=result.ligand_atom_batch,
                    ligand_atom_site_index=result.ligand_atom_site_index,
                )
            else:
                rows = per_site_dcc_dca_rows(
                    pred_centers=result.coarse_centers,
                    pred_scores=result.coarse_scores,
                    pred_batch=result.coarse_batch,
                    gt_centers=result.gt_centers,
                    gt_batch=result.gt_batch,
                    protein_names=result.protein_names,
                    dataset_name=dataset_name,
                    topn_values=self.topn_values,
                    ligand_atom_pos=result.ligand_atom_pos,
                    ligand_atom_batch=result.ligand_atom_batch,
                    ligand_atom_site_index=result.ligand_atom_site_index,
                )
            self.rows_sites.extend(rows)

        if result.merged_seg_prob is not None and result.covered_mask is not None:
            covered = result.covered_mask
            target = result.fine_batch["residue_labels"].new_zeros(result.covered_mask.shape)
            # Global labels are not stored in result; recover via local labels max over covered
            # through local_to_global mapping.
            global_labels = result.merged_seg_prob.new_zeros(result.covered_mask.shape)
            global_labels.scatter_reduce_(
                0,
                result.fine_batch["local_to_global_residue"].long(),
                result.fine_batch["residue_labels"].float(),
                reduce="amax",
                include_self=True,
            )
            prob = result.merged_seg_prob[covered].view(-1)
            y = global_labels[covered].float().view(-1)
            self.seg_bce_sum += float(F.binary_cross_entropy(prob.clamp(1e-6, 1 - 1e-6), y, reduction="sum").item())
            self.seg_count += int(prob.numel())
            self.seg_intersection += float((prob * y).sum().item())
            self.seg_prob_sum += float(prob.sum().item())
            self.seg_target_sum += float(y.sum().item())
            pred = prob >= 0.5
            y_bool = y.bool()
            self.seg_tp += int((pred & y_bool).sum().item())
            self.seg_fp += int((pred & ~y_bool).sum().item())
            self.seg_fn += int((~pred & y_bool).sum().item())
            self.covered_residues += int(covered.sum().item())
            self.total_residues += int(covered.numel())
            self.covered_positive += int((covered & global_labels.bool()).sum().item())
            self.total_positive += int(global_labels.bool().sum().item())

        fine_nearest = _nearest_gt_distances(
            result.fine_centers,
            fine_pred_batch,
            result.gt_centers,
            result.gt_batch,
        )
        coarse_nearest = _nearest_gt_distances(
            result.coarse_centers,
            result.coarse_batch,
            result.gt_centers,
            result.gt_batch,
        )
        self.fine_nearest.extend([float(v) for v in fine_nearest.detach().cpu()])
        self.coarse_nearest.extend([float(v) for v in coarse_nearest.detach().cpu()])
        self.fine_conf.extend([float(v) for v in result.fine_scores.detach().cpu()])
        if fine_nearest.numel() == result.fine_scores.numel():
            self.conf_for_spearman.extend([float(v) for v in result.fine_scores.detach().cpu()])
            self.neg_dist_for_spearman.extend([-float(v) for v in fine_nearest.detach().cpu()])

        for protein_idx in fine_pred_batch.unique(sorted=True):
            idx = torch.where(fine_pred_batch == protein_idx)[0]
            order = torch.argsort(result.fine_scores[idx], descending=True)
            top_idx = idx[order[0]]
            self.top1_conf.append(float(result.fine_scores[top_idx].detach().cpu()))
            gt_idx = torch.where(result.gt_batch == protein_idx)[0]
            if gt_idx.numel() > 0:
                dist = torch.norm(result.gt_centers[gt_idx] - result.fine_centers[top_idx].view(1, 3), dim=-1).min()
                self.top1_nearest.append(float(dist.detach().cpu()))

        if result.crop_counts is not None:
            self.crop_counts.extend([float(v) for v in result.crop_counts.detach().cpu()])
        covered_gt, total_gt = _gt_crop_coverage(
            result.z0,
            result.coarse_batch,
            result.gt_centers,
            result.gt_batch,
            crop_radius=crop_radius,
        )
        self.crop_gt_covered += covered_gt
        self.crop_gt_total += total_gt

    def finalize(self, official_source: str) -> dict[str, float]:
        metrics: dict[str, float] = {}

        for (source, top_label), totals in self.dcc.items():
            finalized = finalize_metric_totals(totals)
            for threshold_key, values in finalized.items():
                diag_key = f"eval/{source}_{top_label}_dcc_{threshold_key}"
                metrics[diag_key] = values["rate"]
                metrics[f"{diag_key}_tp"] = values["tp"]
                metrics[f"{diag_key}_fn"] = values["fn"]
                if source == official_source:
                    key = f"test/dcc_{top_label}_{threshold_key}"
                    metrics[key] = values["rate"]
                    metrics[f"{key}_tp"] = values["tp"]
                    metrics[f"{key}_fn"] = values["fn"]

        for (source, top_label), totals in self.dca.items():
            finalized = finalize_metric_totals(totals)
            for threshold_key, values in finalized.items():
                diag_key = f"eval/{source}_{top_label}_dca_{threshold_key}"
                metrics[diag_key] = values["rate"]
                metrics[f"{diag_key}_tp"] = values["tp"]
                metrics[f"{diag_key}_fn"] = values["fn"]
                if source == official_source:
                    key = f"test/dca_{top_label}_{threshold_key}"
                    metrics[key] = values["rate"]
                    metrics[f"{key}_tp"] = values["tp"]
                    metrics[f"{key}_fn"] = values["fn"]

        for offset in self.legacy_rank_offsets:
            dcc_key = (official_source, "dcc", offset)
            dcc_count = self.legacy_rank_counts[dcc_key]
            if dcc_count > 0:
                metrics[f"dcc_ratio_n_rank_dcc_{offset}"] = self.legacy_rank_sums[dcc_key] / dcc_count

            dca_key = (official_source, "dca", offset)
            dca_count = self.legacy_rank_counts[dca_key]
            if dca_count > 0:
                metrics[f"dca_ratio_n_rank_dca_{offset}"] = self.legacy_rank_sums[dca_key] / dca_count

        if self.seg_count > 0:
            precision = self.seg_tp / max(self.seg_tp + self.seg_fp, 1)
            recall = self.seg_tp / max(self.seg_tp + self.seg_fn, 1)
            metrics["test/seg_bce"] = self.seg_bce_sum / max(self.seg_count, 1)
            metrics["test/seg_dice"] = 1.0 - (
                (2.0 * self.seg_intersection + 1.0)
                / (self.seg_prob_sum + self.seg_target_sum + 1.0)
            )
            metrics["test/seg_precision"] = precision
            metrics["test/seg_recall"] = recall
            metrics["test/seg_f1"] = 2 * precision * recall / max(precision + recall, 1e-12)
            metrics["test/crop_residue_coverage"] = self.covered_residues / max(self.total_residues, 1)
            metrics["test/crop_positive_residue_coverage"] = self.covered_positive / max(self.total_positive, 1)

        metrics["eval/refine_delta_mean"] = _safe_mean(self.fine_nearest) - _safe_mean(self.coarse_nearest)
        if self.fine_conf:
            conf_tensor = torch.tensor(self.fine_conf)
            metrics["eval/confidence_mean"] = float(conf_tensor.mean())
            metrics["eval/confidence_std"] = float(conf_tensor.std(unbiased=False))
            metrics["eval/confidence_min"] = float(conf_tensor.min())
            metrics["eval/confidence_max"] = float(conf_tensor.max())
            metrics["eval/confidence_var"] = float(conf_tensor.var(unbiased=False))
        metrics["eval/top1_conf_mean"] = _safe_mean(self.top1_conf)
        metrics["eval/top1_nearest_gt_dist_mean"] = _safe_mean(self.top1_nearest)
        spearman = _spearman_optional(self.conf_for_spearman, self.neg_dist_for_spearman)
        if spearman is not None:
            metrics["eval/spearman_conf_vs_negative_dist"] = spearman
        metrics["eval/crop_num_residues_mean"] = _safe_mean(self.crop_counts)
        metrics["eval/crop_num_residues_min"] = _safe_min(self.crop_counts)
        metrics["eval/crop_num_residues_max"] = _safe_max(self.crop_counts)
        metrics["eval/crop_gt_center_in_crop_ratio"] = self.crop_gt_covered / max(self.crop_gt_total, 1)
        if "test/crop_positive_residue_coverage" in metrics:
            metrics["eval/crop_positive_residue_coverage"] = metrics["test/crop_positive_residue_coverage"]
        return metrics


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _metric_value(metrics: dict[str, float], key: str) -> float:
    if key in metrics:
        return metrics[key]
    if "/" in key:
        oracle_key = f"oracle/{key.split('/', 1)[1]}"
        if oracle_key in metrics:
            return metrics[oracle_key]
    return float("nan")


def _prefix_metrics(metrics: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}/{key}": value for key, value in metrics.items()}


def _print_summary(
    metrics: dict[str, float],
    top_k: int,
    thresholds: list[float],
    title: str = "Fine Stage-2 Evaluation Summary",
) -> None:
    threshold_keys = [_threshold_key(t) for t in thresholds]
    top_label = f"top{top_k}"
    print(f"\n{title}")
    print("=" * 40)
    print(f"Coarse-only {top_label} DCC:")
    print(
        "  "
        + " ".join(
            f"{t}={_metric_value(metrics, f'eval/coarse_{top_label}_dcc_{t}'):.4f}"
            for t in threshold_keys
        )
    )
    print(f"Fine pipeline {top_label} DCC:")
    print(
        "  "
        + " ".join(
            f"{t}={_metric_value(metrics, f'test/dcc_{top_label}_{t}'):.4f}"
            for t in threshold_keys
        )
    )
    print(f"Fine pipeline {top_label} DCA:")
    print(
        "  "
        + " ".join(
            f"{t}={_metric_value(metrics, f'test/dca_{top_label}_{t}'):.4f}"
            for t in threshold_keys
        )
    )
    print(
        "Official topM: "
        f"DCC@4A={_metric_value(metrics, 'test/dcc_topM_4A'):.4f} "
        f"DCA@4A={_metric_value(metrics, 'test/dca_topM_4A'):.4f}"
    )
    print(
        "Diagnostics: "
        f"refine_delta_mean={_metric_value(metrics, 'eval/refine_delta_mean'):.4f} "
        f"confidence_var={_metric_value(metrics, 'eval/confidence_var'):.4f} "
        f"crop_positive_residue_coverage={_metric_value(metrics, 'eval/crop_positive_residue_coverage'):.4f}"
    )


def _print_legacy_rank_metrics(metrics: dict[str, float], max_rank: int) -> None:
    print("Legacy rank metrics @4A:")
    for metric_name in ("dca", "dcc"):
        values = []
        for rank in range(max_rank):
            key = f"{metric_name}_ratio_n_rank_{metric_name}_{rank}"
            values.append(f"{rank}={_metric_value(metrics, key):.4f}")
        print(f"  {metric_name.upper()}: " + " ".join(values))


def _print_dataset_legacy_metric_lines(
    dataset_name: str,
    metrics: dict[str, float],
    max_rank: int,
) -> None:
    for metric_name in ("dca", "dcc"):
        for rank in range(max_rank):
            key = f"{metric_name}_ratio_n_rank_{metric_name}_{rank}"
            print(f"\n{dataset_name}/{key}:")
            print(_metric_value(metrics, key))


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval_fine_stage.yaml")
def main(cfg: DictConfig) -> None:
    _restore_from_wandb_run(cfg)
    extras(cfg)
    if float(cfg.eval.p_tf) != 0.0:
        raise ValueError("Stage-2 fine evaluation requires eval.p_tf=0.0")
    if cfg.eval.mode not in {"pipeline", "coarse_only", "oracle_gt_crop"}:
        raise ValueError(f"Unknown eval.mode={cfg.eval.mode}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datamodule = hydra.utils.instantiate(cfg.data)
    wrapper = load_stage2_wrapper(
        model_cfg=cfg.model,
        coarse_ckpt_path=cfg.coarse_ckpt_path,
        fine_ckpt_path=cfg.fine_ckpt_path,
        device=device,
    )

    eval_top_k = int(cfg.eval.top_k)
    topn_values: list[TopN] = [int(v) for v in cfg.eval.topn_values]
    invalid_topn = [value for value in topn_values if isinstance(value, int) and value > eval_top_k]
    if invalid_topn:
        raise ValueError(
            f"eval.topn_values contains {invalid_topn}, but eval.top_k={eval_top_k}. "
            "Use topn_values no larger than top_k, or evaluate with a larger top_k checkpoint."
        )
    if bool(cfg.eval.compute_topM):
        topn_values.append("M")
    thresholds = [float(v) for v in cfg.eval.thresholds]
    legacy_rank_offsets = list(range(eval_top_k))
    aggregate_accumulator = EvalAccumulator(
        thresholds=thresholds,
        topn_values=topn_values,
        legacy_rank_offsets=legacy_rank_offsets,
    )
    dataset_accumulators: dict[str, EvalAccumulator] = {}

    official_source = "coarse" if cfg.eval.mode == "coarse_only" else "fine"
    for dataset_name, dataloader in _dataloader_items(datamodule, str(cfg.eval.split)):
        dataset_accumulator = EvalAccumulator(
            thresholds=thresholds,
            topn_values=topn_values,
            legacy_rank_offsets=legacy_rank_offsets,
        )
        dataset_accumulators[dataset_name] = dataset_accumulator
        for batch in tqdm(dataloader, desc=f"eval_fine_stage[{dataset_name}]"):
            batch = batch.to(device)
            with torch.no_grad():
                result = run_fine_stage_batch(
                    wrapper=wrapper,
                    batch=batch,
                    eval_cfg=cfg.eval,
                )
            dataset_accumulator.add_batch(
                result=result,
                dataset_name=dataset_name,
                official_source=official_source,
                crop_radius=float(cfg.eval.crop_radius),
            )
            aggregate_accumulator.add_batch(
                result=result,
                dataset_name=dataset_name,
                official_source=official_source,
                crop_radius=float(cfg.eval.crop_radius),
                store_rows=False,
            )

    aggregate_metrics = aggregate_accumulator.finalize(official_source=official_source)
    dataset_metrics = {
        dataset_name: accumulator.finalize(official_source=official_source)
        for dataset_name, accumulator in dataset_accumulators.items()
    }

    metrics = {
        **aggregate_metrics,
        **_prefix_metrics(aggregate_metrics, "all"),
    }
    for dataset_name, values in dataset_metrics.items():
        metrics.update(_prefix_metrics(values, dataset_name))
    if cfg.eval.mode == "oracle_gt_crop":
        metrics = {f"oracle/{key}": value for key, value in metrics.items()}

    run_name = str(cfg.eval.run_name) if cfg.eval.get("run_name") else Path(str(cfg.fine_ckpt_path)).parent.parent.name
    output_dir = Path(str(cfg.eval.output_dir)) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
    if bool(cfg.eval.save_predictions):
        prediction_rows = [
            row
            for accumulator in dataset_accumulators.values()
            for row in accumulator.rows_predictions
        ]
        site_rows = [
            row
            for accumulator in dataset_accumulators.values()
            for row in accumulator.rows_sites
        ]
        _write_csv(output_dir / "per_protein_predictions.csv", prediction_rows)
        _write_csv(output_dir / "per_site_results.csv", site_rows)

    _print_summary(aggregate_metrics, top_k=eval_top_k, thresholds=thresholds)
    _print_legacy_rank_metrics(aggregate_metrics, max_rank=eval_top_k)
    for dataset_name, values in dataset_metrics.items():
        _print_summary(
            values,
            top_k=eval_top_k,
            thresholds=thresholds,
            title=f"{dataset_name} Fine Stage-2 Evaluation Summary",
        )
        _print_legacy_rank_metrics(values, max_rank=eval_top_k)
        if bool(cfg.eval.get("print_dataset_legacy_metrics", False)):
            _print_dataset_legacy_metric_lines(
                dataset_name=dataset_name,
                metrics=values,
                max_rank=eval_top_k,
            )
    print(f"\nSaved metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
