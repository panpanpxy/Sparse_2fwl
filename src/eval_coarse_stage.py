from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import hydra
import rootutils
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from tqdm.auto import tqdm

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.modules.binding_site_confusion import ProposalCoverageRecall  # noqa: E402
from src.modules.fine_stage_eval import _ligand_site_index  # noqa: E402
from src.modules.fine_stage_metrics import (  # noqa: E402
    dca_success_by_topn,
    dcc_success_by_topn,
    finalize_metric_totals,
    merge_metric_totals,
    new_metric_totals,
)
from src.utils import (  # noqa: E402
    RankedLogger,
    extras,
    instantiate_loggers,
    load_ckpt_path,
    load_run_config_from_wb,
    merge_config_section,
)

log = RankedLogger(__name__, rank_zero_only=True)

REQUIRED_TEST_DATASETS = ("coach420", "holo4k", "pdbbind2020")


def _task_override_keys() -> set[str]:
    keys = set()
    for override in HydraConfig.get().overrides.task:
        normalized = override.lstrip("+~")
        keys.add(normalized.split("=", 1)[0])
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


def _restore_from_wandb_run(cfg: DictConfig) -> None:
    if not cfg.get("wandb_run_id"):
        if not cfg.get("ckpt_path"):
            raise ValueError("Set either wandb_run_id or ckpt_path.")
        return

    if not cfg.get("wandb_entity") or not cfg.get("wandb_project"):
        raise ValueError(
            "wandb_run_id requires both wandb_entity and wandb_project."
        )

    override_keys = _task_override_keys()
    current_data = OmegaConf.create(OmegaConf.to_container(cfg.data, resolve=False))
    cfg_wandb = load_run_config_from_wb(
        entity=str(cfg.wandb_entity),
        project=str(cfg.wandb_project),
        run_id=str(cfg.wandb_run_id),
    )

    if cfg_wandb.get("model") is not None:
        merge_config_section(cfg, cfg_wandb, "model")
    if cfg_wandb.get("data") is not None:
        cfg.data = OmegaConf.create(
            OmegaConf.to_container(cfg_wandb.data, resolve=False)
        )

        # Evaluation must use residue-only graphs even for older W&B runs.
        cfg.data._target_ = current_data._target_
        for key in sorted(override_keys):
            if key == "data":
                cfg.data = current_data
                break
            if not key.startswith("data."):
                continue
            relative_key = key.removeprefix("data.")
            try:
                value = _get_by_dotted_key(current_data, relative_key)
            except Exception:
                continue
            _set_by_dotted_key(cfg.data, relative_key, value)

    cfg.data.shuffle = False
    cfg.data.batch_size = int(cfg.eval.batch_size)

    if "ckpt_path" not in override_keys:
        cfg.ckpt_path = load_ckpt_path(
            ckpt_dir=str(cfg_wandb.callbacks.model_checkpoint.dirpath),
            last=bool(cfg.ckpt_last),
        )


def _torch_load_checkpoint(path: str | Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _load_model(cfg: DictConfig, device: torch.device):
    ckpt_path = Path(str(cfg.ckpt_path))
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Coarse checkpoint does not exist: {ckpt_path}")

    model = hydra.utils.instantiate(cfg.model)
    model.setup("test")
    checkpoint = _torch_load_checkpoint(ckpt_path)
    model.on_load_checkpoint(checkpoint)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model = model.to(device)
    model.eval()

    if model.ema is not None:
        model.ema.to(device)
        model.load_ema_weights()
        model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _test_dataloader_items(datamodule: Any):
    loaders = datamodule.test_dataloader()
    if not isinstance(loaders, (list, tuple)):
        raise RuntimeError(
            "Coarse evaluation requires three named test dataloaders."
        )

    mapping = getattr(datamodule, "test_dataloader_indices", None)
    if mapping is None:
        if len(loaders) != len(REQUIRED_TEST_DATASETS):
            raise RuntimeError(
                "Expected test dataloaders for coach420, holo4k and pdbbind2020."
            )
        mapping = dict(zip(REQUIRED_TEST_DATASETS, range(len(loaders))))

    missing = [name for name in REQUIRED_TEST_DATASETS if name not in mapping]
    if missing:
        raise RuntimeError(f"Missing required test dataloaders: {missing}")
    return [(name, loaders[mapping[name]]) for name in REQUIRED_TEST_DATASETS]


class CoarseDatasetAccumulator:
    def __init__(self, top_k_values: list[int], thresholds: list[float]):
        self.coverage = torch.nn.ModuleDict(
            {
                f"top{top_k}_{self._threshold_label(threshold)}": (
                    ProposalCoverageRecall(threshold=threshold, top_n=top_k)
                )
                for top_k in top_k_values
                for threshold in thresholds
            }
        )
        self.dcc_topm = new_metric_totals()
        self.dca_topm = new_metric_totals()
        self.valid_proposal_sum = 0
        self.protein_count = 0
        self.zero_proposal_count = 0
        self.fewer_than_8_count = 0

    @staticmethod
    def _threshold_label(threshold: float) -> str:
        value = float(threshold)
        return f"{int(value)}A" if value.is_integer() else f"{value:g}A"

    def to(self, device: torch.device) -> "CoarseDatasetAccumulator":
        self.coverage.to(device)
        return self

    def update(self, out: dict[str, torch.Tensor], batch: Any) -> None:
        centers = out["coarse_centers"]
        confidence = out["coarse_confidence"]
        mask = out["coarse_mask"].bool()
        gt_centers = batch["atom"].bindingsite_center
        gt_batch = batch["atom"]["bindingsite_center_batch"].view(-1).long()

        for metric in self.coverage.values():
            metric.update(
                pred_centers=centers,
                pred_confidence=confidence,
                gt_centers=gt_centers,
                gt_batch=gt_batch,
                pred_mask=mask,
            )

        valid_counts = mask.sum(dim=1)
        self.valid_proposal_sum += int(valid_counts.sum().item())
        self.protein_count += int(valid_counts.numel())
        self.zero_proposal_count += int((valid_counts == 0).sum().item())
        self.fewer_than_8_count += int((valid_counts < 8).sum().item())

        batch_size, num_candidates, _ = centers.shape
        pred_batch = torch.arange(
            batch_size, device=centers.device
        ).repeat_interleave(num_candidates)
        flat_mask = mask.reshape(-1)
        pred_centers = centers.reshape(-1, 3)[flat_mask]
        pred_scores = confidence.reshape(-1)[flat_mask]
        pred_batch = pred_batch[flat_mask]

        dcc = dcc_success_by_topn(
            pred_centers=pred_centers,
            pred_scores=pred_scores,
            pred_batch=pred_batch,
            gt_centers=gt_centers,
            gt_batch=gt_batch,
            topn="M",
            thresholds=[4.0],
        )
        merge_metric_totals(self.dcc_topm, dcc)

        ligand_site_index = _ligand_site_index(batch)
        dca = dca_success_by_topn(
            pred_centers=pred_centers,
            pred_scores=pred_scores,
            pred_batch=pred_batch,
            gt_centers=gt_centers,
            gt_batch=gt_batch,
            ligand_atom_pos=batch["ligand"].ligand_coords,
            ligand_atom_batch=batch["ligand"].ligand_coords_batch.view(-1).long(),
            ligand_atom_site_index=ligand_site_index,
            topn="M",
            thresholds=[4.0],
        )
        merge_metric_totals(self.dca_topm, dca)

    def finalize(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for name, metric in self.coverage.items():
            values = metric.compute()
            result[f"crop_recall_{name}"] = float(values["recall"].cpu())
            result[f"crop_covered_gt_{name}"] = float(values["covered_gt"].cpu())
            result[f"crop_missed_gt_{name}"] = float(values["missed_gt"].cpu())
            result[f"crop_total_gt_{name}"] = float(values["total_gt"].cpu())

        dcc = finalize_metric_totals(self.dcc_topm)["4A"]
        dca = finalize_metric_totals(self.dca_topm)["4A"]
        result["topM_dcc_4A"] = float(dcc["rate"])
        result["topM_dcc_4A_tp"] = float(dcc["tp"])
        result["topM_dcc_4A_fn"] = float(dcc["fn"])
        result["topM_dca_4A"] = float(dca["rate"])
        result["topM_dca_4A_tp"] = float(dca["tp"])
        result["topM_dca_4A_fn"] = float(dca["fn"])
        result["average_valid_proposals"] = (
            self.valid_proposal_sum / max(self.protein_count, 1)
        )
        result["proposal_failure_rate"] = (
            self.zero_proposal_count / max(self.protein_count, 1)
        )
        result["fewer_than_8_proposals_rate"] = (
            self.fewer_than_8_count / max(self.protein_count, 1)
        )
        result["num_proteins"] = float(self.protein_count)
        return result


def _write_summary_csv(
    path: Path,
    dataset_metrics: dict[str, dict[str, float]],
) -> None:
    columns = [
        "dataset",
        "crop_recall_top4_12A",
        "crop_recall_top8_12A",
        "crop_recall_top16_12A",
        "crop_recall_top4_16A",
        "crop_recall_top8_16A",
        "crop_recall_top16_16A",
        "average_valid_proposals",
        "proposal_failure_rate",
        "fewer_than_8_proposals_rate",
        "topM_dcc_4A",
        "topM_dca_4A",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for dataset_name, metrics in dataset_metrics.items():
            writer.writerow(
                {
                    "dataset": dataset_name,
                    **{key: metrics[key] for key in columns if key != "dataset"},
                }
            )


def _print_dataset_summary(name: str, metrics: dict[str, float]) -> None:
    print(f"\n{name} coarse-stage evaluation")
    print("=" * 48)
    for threshold in (12, 16):
        values = " ".join(
            f"top{top_k}={metrics[f'crop_recall_top{top_k}_{threshold}A']:.4f}"
            for top_k in (4, 8, 16)
        )
        print(f"Crop recall @{threshold}A: {values}")
    print(
        "Proposal diagnostics: "
        f"mean={metrics['average_valid_proposals']:.3f} "
        f"failure={metrics['proposal_failure_rate']:.4f} "
        f"fewer_than_8={metrics['fewer_than_8_proposals_rate']:.4f}"
    )
    print(
        "Official top-M @4A: "
        f"DCC={metrics['topM_dcc_4A']:.4f} "
        f"DCA={metrics['topM_dca_4A']:.4f}"
    )


@hydra.main(
    version_base="1.3",
    config_path="../configs",
    config_name="eval_coarse_stage.yaml",
)
def main(cfg: DictConfig) -> None:
    _restore_from_wandb_run(cfg)
    extras(cfg)

    top_k_values = [int(value) for value in cfg.eval.top_k_values]
    thresholds = [float(value) for value in cfg.eval.thresholds]
    if top_k_values != [4, 8, 16]:
        log.warning("Expected top_k_values=[4, 8, 16], got %s", top_k_values)
    if max(top_k_values) > int(cfg.model.proposal.max_centers):
        raise ValueError(
            "The largest eval top-K exceeds model.proposal.max_centers: "
            f"{max(top_k_values)} > {cfg.model.proposal.max_centers}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datamodule = hydra.utils.instantiate(cfg.data)
    model = _load_model(cfg, device=device)

    dataset_metrics: dict[str, dict[str, float]] = {}
    for dataset_name, dataloader in _test_dataloader_items(datamodule):
        accumulator = CoarseDatasetAccumulator(
            top_k_values=top_k_values,
            thresholds=thresholds,
        ).to(device)
        for batch in tqdm(dataloader, desc=f"eval_coarse_stage[{dataset_name}]"):
            batch = batch.to(device)
            with torch.inference_mode():
                out = model(batch)
            accumulator.update(out=out, batch=batch)

        dataset_metrics[dataset_name] = accumulator.finalize()
        _print_dataset_summary(dataset_name, dataset_metrics[dataset_name])

    run_name = (
        str(cfg.eval.run_name)
        if cfg.eval.get("run_name")
        else Path(str(cfg.ckpt_path)).parent.parent.name
    )
    output_dir = Path(str(cfg.eval.output_dir)) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w") as handle:
        json.dump(dataset_metrics, handle, indent=2, sort_keys=True)
    _write_summary_csv(output_dir / "crop_recall_summary.csv", dataset_metrics)

    flat_metrics = {
        f"{dataset_name}/{key}": value
        for dataset_name, metrics in dataset_metrics.items()
        for key, value in metrics.items()
    }
    loggers = instantiate_loggers(cfg.get("logger"))
    if loggers:
        loggers[0].log_metrics(flat_metrics)
        loggers[0].finalize("success")

    print(f"\nSaved metrics to: {metrics_path}")
    print(f"Saved summary to: {output_dir / 'crop_recall_summary.csv'}")


if __name__ == "__main__":
    main()
