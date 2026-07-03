#!/usr/bin/env python
"""Analyze connectivity of the atom-to-global-node bipartite subgraph.

The uploaded paper defines graph connectivity structurally using connected
components (CCs), biconnected components (BCCs), and cut nodes. Accordingly,
this script treats ``("atom", "to", "global_node")`` edges as undirected and
reports those quantities. It does not include atom-to-atom edges.
The ``atom`` node type stores residue-level protein nodes in this repository.

In this repository, atom-to-global-node edges are complete bipartite by default.
Therefore, with at least two atom nodes and two global nodes, the expected
subgraph is connected, has one BCC, and has no cut nodes or bridges.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.binding_dataset import BindingDataset
from src.datasets.utils import GraphInfo, load_if_exists


DATASET_ALIASES = {
    "scpdb": "sc-pdb",
    "sc-pdb": "sc-pdb",
    "coach420": "coach420",
    "holo4k": "holo4k",
    "pdbbind": "pdbbind2020",
    "pdbbind2020": "pdbbind2020",
}


@dataclass
class ConnectivityResult:
    num_components: int
    num_biconnected_components: int
    largest_biconnected_component_nodes: int
    num_cut_nodes: int
    num_atom_cut_nodes: int
    num_global_cut_nodes: int
    num_bridges: int


def normalize_dataset_name(dataset: str) -> str:
    try:
        return DATASET_ALIASES[dataset.lower()]
    except KeyError as exc:
        valid = ", ".join(sorted(DATASET_ALIASES))
        raise ValueError(f"Unknown dataset '{dataset}'. Valid names: {valid}") from exc


def load_complex_ids(dataset_path: Path, dataset: str, split: str) -> list[str]:
    split_dir = dataset_path / "splits"

    if dataset == "sc-pdb":
        if split in {"auto", "all"}:
            names = []
            for split_name in ("train", "valid"):
                names.extend(
                    (split_dir / f"{split_name}_ids_scpdb").read_text().splitlines()
                )
        elif split in {"train", "valid"}:
            names = (split_dir / f"{split}_ids_scpdb").read_text().splitlines()
        elif split == "test":
            names = (split_dir / "test_ids_sc-pdb_pdbbind2020").read_text().splitlines()
        else:
            raise ValueError("Invalid sc-pdb split.")

        blocked = set(load_if_exists(split_dir / "scPDB_blacklist.txt"))
        blocked.update(load_if_exists(split_dir / "scPDB_leakage.txt"))
        return [name for name in names if name not in blocked]

    if dataset in {"coach420", "holo4k"}:
        if split not in {"auto", "test", "all"}:
            raise ValueError(f"{dataset} only has a test split.")
        return (split_dir / f"test_ids_{dataset}").read_text().splitlines()

    if dataset == "pdbbind2020":
        split_names = ("train", "valid", "test") if split in {"auto", "all"} else (split,)
        if any(name not in {"train", "valid", "test"} for name in split_names):
            raise ValueError("Invalid pdbbind2020 split.")
        names = []
        for split_name in split_names:
            names.extend(
                (split_dir / f"{split_name}_ids_pdbbind2020").read_text().splitlines()
            )
        return names

    raise ValueError(f"Unsupported dataset: {dataset}")


def build_undirected_adjacency(
    num_atoms: int, num_global_nodes: int, edge_index: torch.Tensor
) -> tuple[list[set[int]], int]:
    """Build a simple undirected bipartite graph and return its unique edge count."""
    num_nodes = num_atoms + num_global_nodes
    adjacency = [set() for _ in range(num_nodes)]

    for atom_idx, global_idx in edge_index.t().tolist():
        if not 0 <= atom_idx < num_atoms:
            raise ValueError(f"Invalid atom index: {atom_idx}")
        if not 0 <= global_idx < num_global_nodes:
            raise ValueError(f"Invalid global-node index: {global_idx}")

        global_offset_idx = num_atoms + global_idx
        adjacency[atom_idx].add(global_offset_idx)
        adjacency[global_offset_idx].add(atom_idx)

    num_edges = sum(len(neighbors) for neighbors in adjacency) // 2
    return adjacency, num_edges


def analyze_connectivity(
    adjacency: list[set[int]], num_atoms: int
) -> ConnectivityResult:
    """Compute CCs, BCCs, articulation points, and bridges using Tarjan DFS."""
    num_nodes = len(adjacency)
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 2 * num_nodes + 100))
    discovery = [-1] * num_nodes
    low = [-1] * num_nodes
    parent = [-1] * num_nodes
    edge_stack: list[tuple[int, int]] = []
    cut_nodes: set[int] = set()
    biconnected_component_sizes: list[int] = []
    num_bridges = 0
    time = 0

    def pop_component(stop_edge: tuple[int, int] | None = None) -> None:
        component_nodes = set()
        while edge_stack:
            edge = edge_stack.pop()
            component_nodes.update(edge)
            if stop_edge is not None and edge == stop_edge:
                break
        if len(component_nodes) >= 3:
            biconnected_component_sizes.append(len(component_nodes))

    def dfs(node: int) -> None:
        nonlocal num_bridges, time
        discovery[node] = low[node] = time
        time += 1
        child_count = 0

        for neighbor in adjacency[node]:
            if discovery[neighbor] == -1:
                parent[neighbor] = node
                child_count += 1
                edge_stack.append((node, neighbor))
                dfs(neighbor)
                low[node] = min(low[node], low[neighbor])

                if low[neighbor] > discovery[node]:
                    num_bridges += 1
                if low[neighbor] >= discovery[node]:
                    if parent[node] != -1 or child_count > 1:
                        cut_nodes.add(node)
                    pop_component((node, neighbor))
            elif neighbor != parent[node] and discovery[neighbor] < discovery[node]:
                low[node] = min(low[node], discovery[neighbor])
                edge_stack.append((node, neighbor))

    num_components = 0
    for node in range(num_nodes):
        if discovery[node] == -1:
            num_components += 1
            dfs(node)
            if edge_stack:
                pop_component()

    return ConnectivityResult(
        num_components=num_components,
        num_biconnected_components=len(biconnected_component_sizes),
        largest_biconnected_component_nodes=max(
            biconnected_component_sizes, default=0
        ),
        num_cut_nodes=len(cut_nodes),
        num_atom_cut_nodes=sum(node < num_atoms for node in cut_nodes),
        num_global_cut_nodes=sum(node >= num_atoms for node in cut_nodes),
        num_bridges=num_bridges,
    )


def summarize_dataset(dataset: BindingDataset) -> dict[str, float | int]:
    totals = {
        "num_graphs": 0,
        "num_atom_nodes": 0,
        "num_global_nodes": 0,
        "num_atom_to_global_edges": 0,
        "connected_graphs": 0,
        "biconnected_graphs": 0,
        "total_connected_components": 0,
        "total_biconnected_components": 0,
        "total_cut_nodes": 0,
        "total_atom_cut_nodes": 0,
        "total_global_cut_nodes": 0,
        "total_bridges": 0,
        "largest_biconnected_component_nodes": 0,
        "possible_bipartite_edges": 0,
    }

    for graph in dataset:
        num_atoms = int(graph["atom"].num_nodes)
        num_global_nodes = int(graph["global_node"].num_nodes)
        edge_index = graph["atom", "to", "global_node"].edge_index
        adjacency, num_edges = build_undirected_adjacency(
            num_atoms, num_global_nodes, edge_index
        )
        result = analyze_connectivity(adjacency, num_atoms)

        totals["num_graphs"] += 1
        totals["num_atom_nodes"] += num_atoms
        totals["num_global_nodes"] += num_global_nodes
        totals["num_atom_to_global_edges"] += num_edges
        totals["possible_bipartite_edges"] += num_atoms * num_global_nodes
        totals["connected_graphs"] += int(result.num_components == 1)
        totals["biconnected_graphs"] += int(
            result.num_components == 1
            and result.num_biconnected_components == 1
            and result.num_cut_nodes == 0
        )
        totals["total_connected_components"] += result.num_components
        totals["total_biconnected_components"] += result.num_biconnected_components
        totals["total_cut_nodes"] += result.num_cut_nodes
        totals["total_atom_cut_nodes"] += result.num_atom_cut_nodes
        totals["total_global_cut_nodes"] += result.num_global_cut_nodes
        totals["total_bridges"] += result.num_bridges
        totals["largest_biconnected_component_nodes"] = max(
            totals["largest_biconnected_component_nodes"],
            result.largest_biconnected_component_nodes,
        )

    num_graphs = totals["num_graphs"]
    num_nodes = totals["num_atom_nodes"] + totals["num_global_nodes"]
    possible_edges = totals.pop("possible_bipartite_edges")
    totals.update(
        {
            "connected_ratio": (
                totals["connected_graphs"] / num_graphs if num_graphs else 0.0
            ),
            "biconnected_ratio": (
                totals["biconnected_graphs"] / num_graphs if num_graphs else 0.0
            ),
            "avg_connected_components": (
                totals["total_connected_components"] / num_graphs
                if num_graphs
                else 0.0
            ),
            "avg_biconnected_components": (
                totals["total_biconnected_components"] / num_graphs
                if num_graphs
                else 0.0
            ),
            "avg_cut_nodes": (
                totals["total_cut_nodes"] / num_graphs if num_graphs else 0.0
            ),
            "avg_bridges": (
                totals["total_bridges"] / num_graphs if num_graphs else 0.0
            ),
            "bipartite_edge_density": (
                totals["num_atom_to_global_edges"] / possible_edges
                if possible_edges
                else 0.0
            ),
            "undirected_average_degree": (
                2 * totals["num_atom_to_global_edges"] / num_nodes
                if num_nodes
                else 0.0
            ),
        }
    )
    return totals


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
    parser.add_argument("--max-neighbours", type=int, default=10)
    parser.add_argument("--neigh-dist-cutoff", type=float, default=10.0)
    parser.add_argument("--num-global-nodes", type=int, default=8)
    parser.add_argument(
        "--global-node-subsample-size",
        type=float,
        default=1.0,
        help="Fraction of atom-global edges retained by BindingDataset.get().",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--force-reload", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    dataset_name = normalize_dataset_name(args.dataset)
    dataset_root = args.root if args.root is not None else args.data_root / dataset_name
    protein_names = load_complex_ids(dataset_root, dataset_name, args.split)
    graph_info = GraphInfo(
        max_neighbours=args.max_neighbours,
        number_of_global_nodes=args.num_global_nodes,
        neigh_dist_cutoff=args.neigh_dist_cutoff,
    )
    dataset = BindingDataset(
        root=dataset_root,
        protein_names=protein_names,
        graph_info=graph_info,
        label=f"atom_global_connectivity_{dataset_name}_{args.split}",
        n_jobs=args.n_jobs,
        random_rotations=False,
        global_node_subsample_size=args.global_node_subsample_size,
        sampling_strategy="fibonacci",
        sample_radius=False,
        force_reload=args.force_reload,
    )

    stats = summarize_dataset(dataset)
    stats["dataset"] = dataset_name
    stats["split"] = args.split
    stats["global_node_subsample_size"] = args.global_node_subsample_size
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
