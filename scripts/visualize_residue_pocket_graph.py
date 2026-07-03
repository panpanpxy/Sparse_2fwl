#!/usr/bin/env python
"""Visualize one residue-level protein graph and its pocket-residue subgraph."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.stat_scpdb_graph import load_complex_ids, normalize_dataset_name
from src.datasets.binding_dataset import BindingDataset
from src.datasets.utils import GraphInfo


def protein_name(graph) -> str:
    name = graph.protein_name
    if isinstance(name, (list, tuple)):
        name = name[0]
    return str(name)


def select_graph(dataset: BindingDataset, name: str | None, index: int):
    if name is None:
        return dataset[index]

    for graph in dataset:
        if protein_name(graph) == name:
            return graph
    raise ValueError(f"Protein '{name}' was not found in the selected dataset split.")


def unique_undirected_edges(edge_index) -> list[tuple[int, int]]:
    """Convert PyG directed edges to deduplicated undirected edges."""
    edges = set()
    for src, dst in edge_index.t().tolist():
        if src == dst:
            continue
        edges.add((src, dst) if src < dst else (dst, src))
    return sorted(edges)


def draw_edges(
    axis,
    positions: np.ndarray,
    edges: list[tuple[int, int]],
    *,
    color: str,
    alpha: float,
    linewidth: float,
) -> None:
    for src, dst in edges:
        segment = positions[[src, dst]]
        axis.plot(
            segment[:, 0],
            segment[:, 1],
            segment[:, 2],
            color=color,
            alpha=alpha,
            linewidth=linewidth,
            zorder=1,
        )


def set_equal_3d_axes(axis, positions: np.ndarray) -> None:
    """Use equal spatial scale across x/y/z."""
    if len(positions) == 0:
        return
    mins = positions.min(axis=0)
    maxs = positions.max(axis=0)
    center = (mins + maxs) / 2
    radius = max(float((maxs - mins).max()) / 2, 1.0)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1, 1, 1))


def visualize_graph(graph, output_path: Path, max_edges: int, seed: int) -> None:
    positions = graph["atom"].pos.detach().cpu().numpy()
    pocket_mask = graph["atom"].y.detach().cpu().numpy().reshape(-1) > 0
    full_edges = unique_undirected_edges(
        graph["atom", "to", "atom"].edge_index.detach().cpu()
    )

    rng = np.random.default_rng(seed)
    if max_edges > 0 and len(full_edges) > max_edges:
        selected = rng.choice(len(full_edges), size=max_edges, replace=False)
        displayed_full_edges = [full_edges[i] for i in selected]
    else:
        displayed_full_edges = full_edges

    pocket_atom_ids = np.flatnonzero(pocket_mask)
    atom_to_pocket = {
        int(atom_id): pocket_id
        for pocket_id, atom_id in enumerate(pocket_atom_ids.tolist())
    }
    pocket_positions = positions[pocket_mask]
    pocket_edges = [
        (atom_to_pocket[src], atom_to_pocket[dst])
        for src, dst in full_edges
        if src in atom_to_pocket and dst in atom_to_pocket
    ]

    figure = plt.figure(figsize=(15, 7), constrained_layout=True)
    full_axis = figure.add_subplot(1, 2, 1, projection="3d")
    pocket_axis = figure.add_subplot(1, 2, 2, projection="3d")

    draw_edges(
        full_axis,
        positions,
        displayed_full_edges,
        color="#8A949E",
        alpha=0.16,
        linewidth=0.45,
    )
    full_axis.scatter(
        positions[~pocket_mask, 0],
        positions[~pocket_mask, 1],
        positions[~pocket_mask, 2],
        s=7,
        color="#AAB2B9",
        alpha=0.45,
        linewidths=0,
        label="Non-pocket residue",
        zorder=2,
    )
    full_axis.scatter(
        pocket_positions[:, 0],
        pocket_positions[:, 1],
        pocket_positions[:, 2],
        s=24,
        color="#D62728",
        edgecolors="#7F0000",
        linewidths=0.25,
        label="Pocket residue",
        zorder=3,
    )
    full_axis.set_title(
        f"Residue-level protein graph\n"
        f"{len(positions)} residues, {len(full_edges)} atom-to-atom edges"
    )
    full_axis.legend(loc="upper right", frameon=False)
    set_equal_3d_axes(full_axis, positions)

    draw_edges(
        pocket_axis,
        pocket_positions,
        pocket_edges,
        color="#4C78A8",
        alpha=0.65,
        linewidth=0.8,
    )
    pocket_axis.scatter(
        pocket_positions[:, 0],
        pocket_positions[:, 1],
        pocket_positions[:, 2],
        s=30,
        color="#D62728",
        edgecolors="#7F0000",
        linewidths=0.3,
        zorder=3,
    )
    pocket_axis.set_title(
        f"Pocket residue induced subgraph\n"
        f"{len(pocket_positions)} residues, {len(pocket_edges)} atom-to-atom edges"
    )
    set_equal_3d_axes(pocket_axis, pocket_positions)

    for axis in (full_axis, pocket_axis):
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
        axis.grid(False)

    figure.suptitle(protein_name(graph), fontsize=16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("data/data"))
    parser.add_argument("--dataset", default="sc-pdb")
    parser.add_argument(
        "--split",
        choices=("auto", "train", "valid", "test", "all"),
        default="auto",
    )
    parser.add_argument("--protein-name", default=None)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--max-edges",
        type=int,
        default=8000,
        help="Maximum full-protein edges to draw; <= 0 draws every edge.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-neighbours", type=int, default=10)
    parser.add_argument("--neigh-dist-cutoff", type=float, default=10.0)
    parser.add_argument("--num-global-nodes", type=int, default=8)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--force-reload", action="store_true")
    args = parser.parse_args()

    dataset_name = normalize_dataset_name(args.dataset)
    dataset_root = args.root if args.root is not None else args.data_root / dataset_name
    names = load_complex_ids(dataset_root, dataset_name, args.split)
    graph_info = GraphInfo(
        max_neighbours=args.max_neighbours,
        number_of_global_nodes=args.num_global_nodes,
        neigh_dist_cutoff=args.neigh_dist_cutoff,
    )
    dataset = BindingDataset(
        root=dataset_root,
        protein_names=names,
        graph_info=graph_info,
        label=f"visualize_{dataset_name}_{args.split}",
        n_jobs=args.n_jobs,
        random_rotations=False,
        global_node_subsample_size=1.0,
        sample_radius=False,
        force_reload=args.force_reload,
    )

    graph = select_graph(dataset, args.protein_name, args.index)
    output_path = args.output or Path(
        f"visualizations/{protein_name(graph)}_residue_pocket_graph.png"
    )
    visualize_graph(graph, output_path, args.max_edges, args.seed)
    print(output_path.resolve())


if __name__ == "__main__":
    main()
