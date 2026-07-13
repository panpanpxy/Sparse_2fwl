#!/usr/bin/env python
"""Measure the distance distribution of Sparse 2-FWL Top-K residue pairs.

The diagnostic reproduces the topology construction in
``Sparse2FWLPocketPredictor._sparse_pair_set`` without running the network. Distances are
reported in the dataset coordinate unit (Angstrom for the binding datasets).
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf


@dataclass
class PairStats:
    count: int
    above_15: int
    above_20: int
    above_25: int
    p50: float
    p90: float
    p95: float
    p99: float
    maximum: float


class StreamingStats:
    """Exact threshold counts plus a bounded-size distance histogram."""

    def __init__(self, thresholds: list[float], bin_width: float):
        self.thresholds = thresholds
        self.bin_width = bin_width
        self.count = 0
        self.above = {threshold: 0 for threshold in thresholds}
        self.maximum = float("nan")
        self.histogram = torch.zeros(0, dtype=torch.long)

    def update(self, distances: torch.Tensor) -> None:
        distances = distances.float().cpu()
        if distances.numel() == 0:
            return
        self.count += distances.numel()
        for threshold in self.thresholds:
            self.above[threshold] += int((distances > threshold).sum())
        current_max = float(distances.max())
        self.maximum = (
            current_max if self.maximum != self.maximum else max(self.maximum, current_max)
        )

        bin_indices = torch.floor(distances / self.bin_width).long()
        update = torch.bincount(bin_indices)
        if update.numel() > self.histogram.numel():
            self.histogram = torch.nn.functional.pad(
                self.histogram, (0, update.numel() - self.histogram.numel())
            )
        self.histogram[:update.numel()] += update

    def quantiles(self) -> list[float]:
        if self.count == 0:
            return [float("nan")] * 4
        cumulative = self.histogram.cumsum(0)
        values = []
        for quantile in (0.50, 0.90, 0.95, 0.99):
            target = max(1, int(self.count * quantile + 0.999999))
            index = int(torch.searchsorted(cumulative, target))
            values.append((index + 0.5) * self.bin_width)
        return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="sparse_2fwl")
    parser.add_argument("--data-root", type=Path, required=True)
    split_choices = ("train", "valid", "coach420", "holo4k", "pdbbind2020")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=split_choices,
        default=("valid", "coach420", "holo4k", "pdbbind2020"),
        help="Datasets to diagnose; defaults to scPDB validation plus three benchmarks.",
    )
    parser.add_argument(
        "--split",
        choices=split_choices,
        default=None,
        help="Backward-compatible single-split override.",
    )
    parser.add_argument("--train-valid-split", default="scpdb")
    parser.add_argument(
        "--graph-cutoff",
        type=float,
        default=None,
        help="Override data.graph_info.neigh_dist_cutoff in Angstrom.",
    )
    parser.add_argument(
        "--k-p",
        type=int,
        default=None,
        help="Override model.backbone.k_p; otherwise read it from the experiment.",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=15.0,
        help="Primary distance cutoff in Angstrom.",
    )
    parser.add_argument(
        "--extra-thresholds",
        type=float,
        nargs="*",
        default=(20.0, 25.0),
        help="Additional Angstrom thresholds reported in the console.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--histogram-bin-width",
        type=float,
        default=0.1,
        help="Angstrom bin width used for approximate aggregate quantiles.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("sparse_pair_topology.csv"),
    )
    return parser.parse_args()


def _isin_sorted(values: torch.Tensor, sorted_candidates: torch.Tensor) -> torch.Tensor:
    """Memory-efficient membership test for non-negative integer pair keys."""
    if values.numel() == 0 or sorted_candidates.numel() == 0:
        return torch.zeros_like(values, dtype=torch.bool)
    indices = torch.searchsorted(sorted_candidates, values)
    valid = indices < sorted_candidates.numel()
    indices = indices.clamp(max=sorted_candidates.numel() - 1)
    return valid & (sorted_candidates[indices] == values)


def _topk_pairs(pos: torch.Tensor, k_p: int) -> tuple[torch.Tensor, torch.Tensor]:
    num_residues = pos.shape[0]
    if k_p <= 0 or num_residues <= 1:
        empty = torch.empty(0, dtype=torch.long)
        return empty, empty
    distances = torch.cdist(pos.float(), pos.float())
    distances.fill_diagonal_(float("inf"))
    k = min(k_p, num_residues - 1)
    nearest = torch.topk(distances, k=k, largest=False).indices
    src = torch.arange(num_residues).repeat_interleave(k)
    return src, nearest.reshape(-1)


def _distances(pos: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    if src.numel() == 0:
        return torch.empty(0, dtype=torch.float32)
    return (pos[src].float() - pos[dst].float()).norm(dim=-1).cpu()


def _stats(distances: torch.Tensor) -> PairStats:
    if distances.numel() == 0:
        return PairStats(0, 0, 0, 0, *(float("nan"),) * 5)
    quantiles = torch.quantile(
        distances, torch.tensor([0.50, 0.90, 0.95, 0.99])
    ).tolist()
    return PairStats(
        count=distances.numel(),
        above_15=int((distances > 15.0).sum()),
        above_20=int((distances > 20.0).sum()),
        above_25=int((distances > 25.0).sum()),
        p50=quantiles[0],
        p90=quantiles[1],
        p95=quantiles[2],
        p99=quantiles[3],
        maximum=float(distances.max()),
    )


def _prefix_stats(prefix: str, stats: PairStats) -> dict[str, int | float]:
    return {f"{prefix}_{field.name}": getattr(stats, field.name) for field in fields(stats)}


def _protein_name(batch: object, index: int) -> str:
    names = getattr(batch, "protein_name", None)
    if isinstance(names, (list, tuple)) and names:
        return str(names[0])
    if names is not None:
        return str(names)
    return f"protein_{index}"


def _analyse_batch(batch: object, k_p: int, index: int) -> tuple[dict, dict[str, torch.Tensor]]:
    pos = batch["atom"].pos.detach().cpu()
    edge_index = batch["atom", "to", "atom"].edge_index.detach().cpu().long()
    num_residues = pos.shape[0]

    topk_src, topk_dst = _topk_pairs(pos, k_p)
    topk_keys = torch.unique(topk_src * num_residues + topk_dst, sorted=True)
    topk_src = torch.div(topk_keys, num_residues, rounding_mode="floor")
    topk_dst = topk_keys % num_residues

    base_keys = torch.unique(
        torch.cat((
            edge_index[0] * num_residues + edge_index[1],
            edge_index[1] * num_residues + edge_index[0],
        )),
        sorted=True,
    )
    added_mask = ~_isin_sorted(topk_keys, base_keys)
    added_src, added_dst = topk_src[added_mask], topk_dst[added_mask]

    self_nodes = torch.arange(num_residues)
    final_keys = torch.unique(
        torch.cat((base_keys, topk_keys, self_nodes * num_residues + self_nodes)),
        sorted=True,
    )
    final_src = torch.div(final_keys, num_residues, rounding_mode="floor")
    final_dst = final_keys % num_residues
    nonself = final_src != final_dst

    groups = {
        "topk_all": _distances(pos, topk_src, topk_dst),
        "topk_added": _distances(pos, added_src, added_dst),
        "pair_set": _distances(pos, final_src[nonself], final_dst[nonself]),
    }
    row: dict[str, str | int | float] = {
        "protein_name": _protein_name(batch, index),
        "num_residues": num_residues,
    }
    for name, distances in groups.items():
        row.update(_prefix_stats(name, _stats(distances)))
    return row, groups


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def _new_aggregate(
    thresholds: list[float], histogram_bin_width: float
) -> dict[str, StreamingStats]:
    return {
        name: StreamingStats(thresholds, histogram_bin_width)
        for name in ("topk_all", "topk_added", "pair_set")
    }


def _print_summary(
    label: str,
    aggregate: dict[str, StreamingStats],
    protein_count: int,
    proteins_with_long_topk: int,
    cutoff: float,
) -> None:
    print(f"\n=== {label}: proteins={protein_count} ===")
    for name, stats in aggregate.items():
        p50, p90, p95, p99 = stats.quantiles()
        print(
            f"{name}: count={stats.count:,} p50~={p50:.2f} "
            f"p90~={p90:.2f} p95~={p95:.2f} "
            f"p99~={p99:.2f} max={stats.maximum:.2f} A"
        )
        for threshold in stats.thresholds:
            count = stats.above[threshold]
            print(
                f"  > {threshold:g} A: {count:,}/{stats.count:,} "
                f"({_ratio(count, stats.count):.2%})"
            )
    print(
        f"proteins with any Top-K pair > {cutoff:g} A: "
        f"{proteins_with_long_topk}/{protein_count} "
        f"({_ratio(proteins_with_long_topk, protein_count):.2%})"
    )


def main() -> None:
    args = parse_args()
    if args.k_p is not None and args.k_p < 0:
        raise SystemExit("--k-p must be non-negative.")
    if args.graph_cutoff is not None and args.graph_cutoff <= 0:
        raise SystemExit("--graph-cutoff must be positive.")
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive.")
    if args.histogram_bin_width <= 0:
        raise SystemExit("--histogram-bin-width must be positive.")

    config_dir = str(PROJECT_ROOT / "configs")
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name="train", overrides=[f"experiment={args.experiment}"])

    OmegaConf.update(cfg, "train_valid_split", args.train_valid_split, force_add=True)
    OmegaConf.update(cfg, "data.root", str(args.data_root))
    if args.graph_cutoff is not None:
        OmegaConf.update(
            cfg, "data.graph_info.neigh_dist_cutoff", args.graph_cutoff
        )
    OmegaConf.update(cfg, "data.batch_size", 1)
    OmegaConf.update(cfg, "data.shuffle", False)
    OmegaConf.update(cfg, "data.num_workers", 0)
    OmegaConf.update(cfg, "data.persistent_workers", False)
    OmegaConf.update(cfg, "data.pin_memory", False)
    OmegaConf.update(cfg, "data.prefetch_factor", None)

    configured_k_p = OmegaConf.select(cfg, "model.backbone.k_p")
    k_p = args.k_p if args.k_p is not None else int(configured_k_p)
    datamodule = instantiate(cfg.data)
    rows = []
    thresholds = sorted(set((args.cutoff, *args.extra_thresholds)))
    splits = [args.split] if args.split is not None else list(args.splits)
    combined = _new_aggregate(thresholds, args.histogram_bin_width)
    split_results = []

    for split in splits:
        loader = datamodule._create_dataloader(split)
        aggregate = _new_aggregate(thresholds, args.histogram_bin_width)
        protein_count = 0
        proteins_with_long_topk = 0
        for index, batch in enumerate(loader):
            if args.limit is not None and index >= args.limit:
                break
            row, groups = _analyse_batch(batch, k_p, index)
            row = {"dataset": split, **row}
            rows.append(row)
            protein_count += 1
            for name, distances in groups.items():
                aggregate[name].update(distances)
                combined[name].update(distances)
            proteins_with_long_topk += int((groups["topk_all"] > args.cutoff).any())
        split_results.append(
            (split, aggregate, protein_count, proteins_with_long_topk)
        )

    if not rows:
        raise SystemExit(f"No proteins found in splits {splits!r}.")

    output_path = args.output_csv
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"experiment={args.experiment} splits={','.join(splits)} proteins={len(rows)} "
        f"k_p={k_p} graph_cutoff={cfg.data.graph_info.neigh_dist_cutoff} A"
    )
    for split, aggregate, protein_count, long_count in split_results:
        _print_summary(split, aggregate, protein_count, long_count, args.cutoff)
    if len(split_results) > 1:
        total_long = sum(result[3] for result in split_results)
        _print_summary("combined", combined, len(rows), total_long, args.cutoff)
    print(f"per-protein CSV: {output_path}")


if __name__ == "__main__":
    main()
