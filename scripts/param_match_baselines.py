#!/usr/bin/env python
"""Find Hydra baseline configurations closest to a target parameter count.

The search instantiates the complete EquiPocketWrapper for every candidate so
the reported counts include atom/bond embeddings, the selected baseline encoder,
and the shared prediction head. Only existing capacity parameters are changed:
``model.backbone.out_features`` and the selected encoder's depth.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("PROJECT_ROOT", str(PROJECT_ROOT))

try:
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
except ImportError as exc:
    raise SystemExit(
        "Hydra is required. Activate the VN-EGNN training environment before "
        "running this script."
    ) from exc


@dataclass(frozen=True)
class BaselineSpec:
    method: str
    experiment: str
    depth_key: str | None
    minimum_layers: int = 1


@dataclass
class MatchResult:
    method: str
    target_parameters: int
    hidden_dimension: int
    layers: int
    message_dimension: int
    total_parameters: int
    trainable_parameters: int
    non_trainable_parameters: int
    absolute_difference: int
    hydra_overrides: str
    train_command: str


BASELINES = {
    "gcn": BaselineSpec(
        method="gcn",
        experiment="equipocket_baselines/gcn",
        depth_key="gcn_depth",
    ),
    "gcn2": BaselineSpec(
        method="gcn2",
        experiment="equipocket_baselines/gcn2",
        depth_key="gcn2_depth",
    ),
    "gat": BaselineSpec(
        method="gat",
        experiment="equipocket_baselines/gat",
        depth_key="gat_depth",
    ),
    "gat_gcn": BaselineSpec(
        method="gat_gcn",
        experiment="equipocket_baselines/gat_gcn",
        depth_key=None,
        minimum_layers=2,
    ),
    "schnet": BaselineSpec(
        method="schnet",
        experiment="equipocket_baselines/schnet",
        depth_key="schnet_depth",
    ),
    "egnn": BaselineSpec(
        method="egnn",
        experiment="equipocket_baselines/egnn",
        depth_key="egnn_depth",
    ),
}


def count_parameters(model) -> tuple[int, int, int]:
    """Return total, trainable, and non-trainable parameter counts."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return total, trainable, total - trainable


def candidate_overrides(
    spec: BaselineSpec, hidden_dimension: int, layers: int
) -> list[str]:
    overrides = [
        f"experiment={spec.experiment}",
        f"model.backbone.out_features={hidden_dimension}",
    ]
    if spec.method == "gat_gcn":
        overrides.extend(
            [
                "model.backbone.global_structure_kwargs.gat_depth=1",
                (
                    "model.backbone.global_structure_kwargs.gcn_depth="
                    f"{layers - 1}"
                ),
            ]
        )
    else:
        overrides.append(
            "model.backbone.global_structure_kwargs."
            f"{spec.depth_key}={layers}"
        )
    return overrides


def instantiate_and_count(
    spec: BaselineSpec, hidden_dimension: int, layers: int
) -> tuple[int, int, int]:
    """Compose and instantiate one complete model candidate."""
    overrides = candidate_overrides(spec, hidden_dimension, layers)
    try:
        cfg = compose(config_name="train", overrides=overrides)
        model = instantiate(cfg.model)
    except Exception as exc:
        override_text = " ".join(overrides)
        raise RuntimeError(
            f"Failed to instantiate {spec.method} with overrides: {override_text}"
        ) from exc

    counts = count_parameters(model)
    del model
    gc.collect()
    return counts


def make_result(
    spec: BaselineSpec,
    target: int,
    hidden_dimension: int,
    layers: int,
    counts: tuple[int, int, int],
) -> MatchResult:
    total, trainable, non_trainable = counts
    overrides = candidate_overrides(spec, hidden_dimension, layers)
    override_text = " ".join(overrides[1:])
    command = f"python src/train.py {' '.join(overrides)}"
    return MatchResult(
        method=spec.method,
        target_parameters=target,
        hidden_dimension=hidden_dimension,
        layers=layers,
        # Current baselines use out_features for both hidden and message width.
        message_dimension=hidden_dimension,
        total_parameters=total,
        trainable_parameters=trainable,
        non_trainable_parameters=non_trainable,
        absolute_difference=abs(total - target),
        hydra_overrides=override_text,
        train_command=command,
    )


def search_one_depth(
    spec: BaselineSpec,
    target: int,
    layers: int,
    min_hidden: int,
    max_hidden: int,
) -> MatchResult:
    """Binary-search the monotonic hidden-width parameter count for one depth."""
    cache: dict[int, tuple[int, int, int]] = {}

    def evaluate(hidden_dimension: int) -> MatchResult:
        if hidden_dimension not in cache:
            cache[hidden_dimension] = instantiate_and_count(
                spec, hidden_dimension, layers
            )
        return make_result(
            spec, target, hidden_dimension, layers, cache[hidden_dimension]
        )

    low = min_hidden
    high = max_hidden
    candidates: dict[int, MatchResult] = {}

    while low <= high:
        middle = (low + high) // 2
        result = evaluate(middle)
        candidates[middle] = result
        if result.total_parameters < target:
            low = middle + 1
        elif result.total_parameters > target:
            high = middle - 1
        else:
            return result

    # Evaluate neighboring widths because binary search stops around the crossing.
    neighbor_start = max(min_hidden, high - 2)
    neighbor_end = min(max_hidden, low + 2)
    for hidden_dimension in range(neighbor_start, neighbor_end + 1):
        candidates[hidden_dimension] = evaluate(hidden_dimension)

    return min(
        candidates.values(),
        key=lambda result: (
            result.absolute_difference,
            result.total_parameters > target,
            result.hidden_dimension,
        ),
    )


def search_baseline(
    spec: BaselineSpec,
    target: int,
    depths: list[int],
    min_hidden: int,
    max_hidden: int,
) -> MatchResult:
    valid_depths = [depth for depth in depths if depth >= spec.minimum_layers]
    if not valid_depths:
        raise ValueError(
            f"{spec.method} requires at least {spec.minimum_layers} total layers. "
            "Expand --depths."
        )
    results = [
        search_one_depth(spec, target, layers, min_hidden, max_hidden)
        for layers in valid_depths
    ]
    best = min(
        results,
        key=lambda result: (
            result.absolute_difference,
            result.total_parameters > target,
            result.layers,
        ),
    )
    if best.hidden_dimension in {min_hidden, max_hidden}:
        print(
            f"Warning: {spec.method} selected the hidden-dimension search boundary "
            f"({best.hidden_dimension}). Consider expanding --min-hidden/--max-hidden.",
            file=sys.stderr,
        )
    return best


def format_number(value: int) -> str:
    return f"{value:,}"


def print_table(results: list[MatchResult]) -> None:
    columns: list[tuple[str, str, Any]] = [
        ("Method", "method", str),
        ("Target", "target_parameters", format_number),
        ("Hidden", "hidden_dimension", str),
        ("Layers", "layers", str),
        ("Message", "message_dimension", str),
        ("Total", "total_parameters", format_number),
        ("Trainable", "trainable_parameters", format_number),
        ("Non-trainable", "non_trainable_parameters", format_number),
        ("Abs. diff", "absolute_difference", format_number),
    ]
    rows = [
        [formatter(getattr(result, attribute)) for _, attribute, formatter in columns]
        for result in results
    ]
    widths = [
        max(len(title), *(len(row[index]) for row in rows))
        for index, (title, _, _) in enumerate(columns)
    ]
    header = " | ".join(
        title.ljust(widths[index]) for index, (title, _, _) in enumerate(columns)
    )
    separator = "-+-".join("-" * width for width in widths)
    print(header)
    print(separator)
    for row in rows:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))

    print("\nExact training commands:")
    for result in results:
        print(f"\n# {result.method.upper()}\n{result.train_command}")


def matched_config_text(result: MatchResult) -> str:
    target_label = f"{result.target_parameters / 1_000_000:.2f}m".replace(".", "p")
    spec = BASELINES[result.method]
    if result.method == "gat_gcn":
        depth_config = (
            "      gat_depth: 1\n"
            f"      gcn_depth: {result.layers - 1}"
        )
    else:
        depth_config = f"      {spec.depth_key}: {result.layers}"
    return f"""# @package _global_

# Generated by scripts/param_match_baselines.py.
# Measured total parameters: {result.total_parameters}
# Target parameters: {result.target_parameters}
defaults:
  - /experiment/equipocket_baselines/{result.method}

baseline_name: {result.method}_matched_{target_label}

model:
  backbone:
    out_features: {result.hidden_dimension}
    global_structure_kwargs:
{depth_config}
"""


def write_configs(results: list[MatchResult], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        path = output_dir / f"{result.method}.yaml"
        path.write_text(matched_config_text(result))
        print(f"Wrote {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=1_200_000)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=tuple(BASELINES),
        default=list(BASELINES),
    )
    parser.add_argument(
        "--depths",
        type=int,
        nargs="+",
        default=list(range(1, 9)),
        help="Existing encoder depth values to search.",
    )
    parser.add_argument("--min-hidden", type=int, default=32)
    parser.add_argument("--max-hidden", type=int, default=1024)
    parser.add_argument(
        "--write-configs",
        action="store_true",
        help="Write measured matched configs after the search.",
    )
    parser.add_argument(
        "--config-output-dir",
        type=Path,
        default=Path("configs/experiment/equipocket_baselines_matched_1p20m"),
    )
    parser.add_argument("--json-output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.target <= 0:
        raise SystemExit("--target must be positive.")
    if args.min_hidden <= 0 or args.max_hidden < args.min_hidden:
        raise SystemExit("Require 0 < --min-hidden <= --max-hidden.")
    if any(depth <= 0 for depth in args.depths):
        raise SystemExit("All --depths values must be positive.")

    config_dir = str(PROJECT_ROOT / "configs")
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        results = [
            search_baseline(
                BASELINES[method],
                args.target,
                args.depths,
                args.min_hidden,
                args.max_hidden,
            )
            for method in args.methods
        ]

    print_table(results)
    if args.write_configs:
        write_configs(results, PROJECT_ROOT / args.config_output_dir)
    if args.json_output is not None:
        output_path = PROJECT_ROOT / args.json_output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps([asdict(result) for result in results], indent=2))
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
