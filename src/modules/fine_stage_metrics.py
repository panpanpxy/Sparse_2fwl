from __future__ import annotations

from collections import defaultdict
from typing import Literal

import torch
from torch import Tensor

from src.modules.metrics import cal_unique_lig_index


TopN = int | Literal["M"]


def _as_threshold_key(threshold: float) -> str:
    value = float(threshold)
    return f"{int(value)}A" if value.is_integer() else f"{value:g}A"


def _selected_prediction_indices(
    pred_scores: Tensor,
    protein_pred_idx: Tensor,
    topn: TopN,
    num_gt: int,
) -> Tensor:
    if protein_pred_idx.numel() == 0:
        return protein_pred_idx

    keep = num_gt if topn == "M" else int(topn)
    keep = min(max(keep, 0), int(protein_pred_idx.numel()))
    if keep == 0:
        return protein_pred_idx[:0]

    local_order = torch.argsort(pred_scores[protein_pred_idx].view(-1), descending=True)
    return protein_pred_idx[local_order[:keep]]


def dcc_success_by_topn(
    pred_centers: Tensor,
    pred_scores: Tensor,
    pred_batch: Tensor,
    gt_centers: Tensor,
    gt_batch: Tensor,
    topn: TopN,
    thresholds: list[float],
) -> dict[str, dict[str, float]]:
    """
    DCC success rate over GT binding-site centers, evaluated independently per protein.

    If topn == "M", select M predictions where M is the number of GT centers for that
    protein.
    """
    pred_centers = pred_centers.detach()
    pred_scores = pred_scores.detach().view(-1)
    pred_batch = pred_batch.detach().view(-1).long()
    gt_centers = gt_centers.detach()
    gt_batch = gt_batch.detach().view(-1).long()

    stats = {
        _as_threshold_key(t): {"tp": 0, "fn": 0}
        for t in thresholds
    }

    for protein_idx in gt_batch.unique(sorted=True):
        gt_idx = torch.where(gt_batch == protein_idx)[0]
        pred_idx = torch.where(pred_batch == protein_idx)[0]
        selected_idx = _selected_prediction_indices(
            pred_scores=pred_scores,
            protein_pred_idx=pred_idx,
            topn=topn,
            num_gt=int(gt_idx.numel()),
        )

        if selected_idx.numel() == 0:
            for threshold in thresholds:
                key = _as_threshold_key(threshold)
                stats[key]["fn"] += int(gt_idx.numel())
            continue

        dists = torch.cdist(gt_centers[gt_idx].float(), pred_centers[selected_idx].float())
        nearest = dists.min(dim=1).values
        for threshold in thresholds:
            key = _as_threshold_key(threshold)
            success = nearest < float(threshold)
            stats[key]["tp"] += int(success.sum().item())
            stats[key]["fn"] += int((~success).sum().item())

    return {
        key: {
            "rate": values["tp"] / max(values["tp"] + values["fn"], 1),
            "tp": float(values["tp"]),
            "fn": float(values["fn"]),
        }
        for key, values in stats.items()
    }


def _ligand_site_groups(
    ligand_atom_pos: Tensor,
    ligand_atom_batch: Tensor,
    ligand_atom_site_index: Tensor,
    protein_idx: Tensor,
) -> list[Tensor]:
    site_ids = ligand_atom_site_index[ligand_atom_batch == protein_idx].unique(sorted=True)
    return [
        ligand_atom_pos[ligand_atom_site_index == site_id].float()
        for site_id in site_ids
    ]


def dca_success_by_topn(
    pred_centers: Tensor,
    pred_scores: Tensor,
    pred_batch: Tensor,
    gt_centers: Tensor,
    gt_batch: Tensor,
    ligand_atom_pos: Tensor,
    ligand_atom_batch: Tensor,
    ligand_atom_site_index: Tensor,
    topn: TopN,
    thresholds: list[float],
) -> dict[str, dict[str, float]]:
    """
    DCA success rate over GT binding sites.

    DCA uses ligand atoms belonging to each GT site. It does not approximate DCA by
    GT center distance.
    """
    pred_centers = pred_centers.detach()
    pred_scores = pred_scores.detach().view(-1)
    pred_batch = pred_batch.detach().view(-1).long()
    gt_centers = gt_centers.detach()
    gt_batch = gt_batch.detach().view(-1).long()
    ligand_atom_batch = ligand_atom_batch.detach().view(-1).long()
    ligand_atom_site_index = ligand_atom_site_index.detach().view(-1).long()

    stats = {
        _as_threshold_key(t): {"tp": 0, "fn": 0}
        for t in thresholds
    }

    for protein_idx in gt_batch.unique(sorted=True):
        gt_idx = torch.where(gt_batch == protein_idx)[0]
        pred_idx = torch.where(pred_batch == protein_idx)[0]
        selected_idx = _selected_prediction_indices(
            pred_scores=pred_scores,
            protein_pred_idx=pred_idx,
            topn=topn,
            num_gt=int(gt_idx.numel()),
        )
        ligand_groups = _ligand_site_groups(
            ligand_atom_pos=ligand_atom_pos,
            ligand_atom_batch=ligand_atom_batch,
            ligand_atom_site_index=ligand_atom_site_index,
            protein_idx=protein_idx,
        )
        if len(ligand_groups) != int(gt_idx.numel()):
            raise RuntimeError(
                "Strict DCA requires one ligand-atom group per GT binding-site center "
                f"for protein batch index {int(protein_idx.item())}; got "
                f"{len(ligand_groups)} ligand groups and {int(gt_idx.numel())} GT centers."
            )

        if selected_idx.numel() == 0:
            for threshold in thresholds:
                key = _as_threshold_key(threshold)
                stats[key]["fn"] += int(gt_idx.numel())
            continue

        selected = pred_centers[selected_idx].float()
        center_dists = torch.cdist(gt_centers[gt_idx].float(), selected)
        nearest_pred_local = center_dists.argmin(dim=1)

        for site_local, pred_local in enumerate(nearest_pred_local.tolist()):
            pred_center = selected[pred_local]
            ligand_atoms = ligand_groups[site_local]
            dca = torch.norm(ligand_atoms - pred_center.view(1, 3), dim=-1).min()
            for threshold in thresholds:
                key = _as_threshold_key(threshold)
                if bool(dca < float(threshold)):
                    stats[key]["tp"] += 1
                else:
                    stats[key]["fn"] += 1

    return {
        key: {
            "rate": values["tp"] / max(values["tp"] + values["fn"], 1),
            "tp": float(values["tp"]),
            "fn": float(values["fn"]),
        }
        for key, values in stats.items()
    }


def per_site_dcc_dca_rows(
    pred_centers: Tensor,
    pred_scores: Tensor,
    pred_batch: Tensor,
    gt_centers: Tensor,
    gt_batch: Tensor,
    protein_names: list[str],
    dataset_name: str,
    topn_values: list[TopN],
    ligand_atom_pos: Tensor | None = None,
    ligand_atom_batch: Tensor | None = None,
    ligand_atom_site_index: Tensor | None = None,
) -> list[dict[str, float | int | str | None]]:
    rows: list[dict[str, float | int | str | None]] = []

    for protein_idx in gt_batch.unique(sorted=True):
        protein_int = int(protein_idx.item())
        gt_idx = torch.where(gt_batch == protein_idx)[0]
        pred_idx = torch.where(pred_batch == protein_idx)[0]
        ligand_groups = None
        if (
            ligand_atom_pos is not None
            and ligand_atom_batch is not None
            and ligand_atom_site_index is not None
        ):
            ligand_groups = _ligand_site_groups(
                ligand_atom_pos=ligand_atom_pos,
                ligand_atom_batch=ligand_atom_batch,
                ligand_atom_site_index=ligand_atom_site_index,
                protein_idx=protein_idx,
            )

        for topn in topn_values:
            selected_idx = _selected_prediction_indices(
                pred_scores=pred_scores,
                protein_pred_idx=pred_idx,
                topn=topn,
                num_gt=int(gt_idx.numel()),
            )
            if selected_idx.numel() == 0:
                for site_local, gt_global in enumerate(gt_idx.tolist()):
                    gt = gt_centers[gt_global].detach().cpu()
                    rows.append(
                        {
                            "protein_id": protein_names[protein_int],
                            "dataset_name": dataset_name,
                            "site_id": site_local,
                            "gt_center_x": float(gt[0]),
                            "gt_center_y": float(gt[1]),
                            "gt_center_z": float(gt[2]),
                            "topN": str(topn),
                            "dcc": None,
                            "dca": None,
                            "dcc_success_4A": False,
                            "dca_success_4A": None,
                            "matched_pred_rank": None,
                            "matched_pred_confidence": None,
                        }
                    )
                continue

            selected = pred_centers[selected_idx].float()
            selected_scores = pred_scores[selected_idx].view(-1)
            dists = torch.cdist(gt_centers[gt_idx].float(), selected)
            nearest_dist, nearest_local = dists.min(dim=1)

            for site_local, gt_global in enumerate(gt_idx.tolist()):
                matched_local = int(nearest_local[site_local].item())
                matched_idx = selected_idx[matched_local]
                gt = gt_centers[gt_global].detach().cpu()
                dca_value = None
                dca_success = None
                if ligand_groups is not None and site_local < len(ligand_groups):
                    dca_tensor = torch.norm(
                        ligand_groups[site_local] - selected[matched_local].view(1, 3),
                        dim=-1,
                    ).min()
                    dca_value = float(dca_tensor.item())
                    dca_success = dca_value < 4.0
                rows.append(
                    {
                        "protein_id": protein_names[protein_int],
                        "dataset_name": dataset_name,
                        "site_id": site_local,
                        "gt_center_x": float(gt[0]),
                        "gt_center_y": float(gt[1]),
                        "gt_center_z": float(gt[2]),
                        "topN": str(topn),
                        "dcc": float(nearest_dist[site_local].item()),
                        "dca": dca_value,
                        "dcc_success_4A": bool(nearest_dist[site_local] < 4.0),
                        "dca_success_4A": dca_success,
                        "matched_pred_rank": matched_local + 1,
                        "matched_pred_confidence": float(selected_scores[matched_local].item()),
                    }
                )

    return rows


def merge_metric_totals(
    totals: dict[str, dict[str, float]],
    update: dict[str, dict[str, float]],
) -> None:
    for key, values in update.items():
        totals[key]["tp"] += float(values["tp"])
        totals[key]["fn"] += float(values["fn"])


def finalize_metric_totals(
    totals: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    return {
        key: {
            "rate": values["tp"] / max(values["tp"] + values["fn"], 1.0),
            "tp": values["tp"],
            "fn": values["fn"],
        }
        for key, values in totals.items()
    }


def new_metric_totals() -> dict[str, dict[str, float]]:
    return defaultdict(lambda: {"tp": 0.0, "fn": 0.0})

