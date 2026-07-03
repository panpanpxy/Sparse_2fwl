#!/usr/bin/env python
"""Measure connectivity of pocket-residue subgraphs, optionally with global nodes.

The paper defines connectivity for simple undirected graphs using connected
components (CCs), biconnected components (BCCs), and cut nodes. For each protein:

1. Keep pocket residues, identified by ``graph["atom"].y == 1``.
2. Keep atom-to-atom edges induced by those pocket residues.
3. Optionally add global nodes and pocket-residue-to-global-node edges.
4. Convert the result to a deduplicated simple undirected graph.
5. Compute CC, BCC, and cut-node statistics.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.stat_scpdb_graph import load_complex_ids, normalize_dataset_name
from src.datasets.binding_dataset import BindingDataset
from src.datasets.utils import GraphInfo


def add_undirected_edge(
    adjacency: list[set[int]], edges: set[tuple[int, int]], src: int, dst: int
) -> None:
    """Add one edge to a simple undirected graph."""
    if src == dst:
        return
    edge = (src, dst) if src < dst else (dst, src)
    if edge in edges:
        return
    edges.add(edge)
    adjacency[src].add(dst)
    adjacency[dst].add(src)


def build_pocket_global_subgraph(
    graph,
    selected_global_ids: list[int] | None = None,
    include_global_nodes: bool = True,
) -> tuple[list[set[int]], set[tuple[int, int]], int, int]:
    """Build a simple undirected pocket subgraph, optionally with global nodes."""
    pocket_mask = graph["atom"].y.reshape(-1) > 0
    pocket_atom_ids = pocket_mask.nonzero(as_tuple=False).reshape(-1).tolist()
    atom_to_local = {
        atom_id: local_id for local_id, atom_id in enumerate(pocket_atom_ids)
    }

    num_pocket_nodes = len(pocket_atom_ids)
    if not include_global_nodes:
        selected_global_ids = []
    elif selected_global_ids is None:
        selected_global_ids = list(range(int(graph["global_node"].num_nodes)))
    global_to_local = {
        global_id: num_pocket_nodes + local_id
        for local_id, global_id in enumerate(selected_global_ids)
    }
    num_global_nodes = len(selected_global_ids)
    num_nodes = num_pocket_nodes + num_global_nodes
    adjacency = [set() for _ in range(num_nodes)]
    edges: set[tuple[int, int]] = set()

    atom_atom_edges = graph["atom", "to", "atom"].edge_index.t().tolist()
    for src_atom, dst_atom in atom_atom_edges:
        if src_atom in atom_to_local and dst_atom in atom_to_local:
            add_undirected_edge(
                adjacency,
                edges,
                atom_to_local[src_atom],
                atom_to_local[dst_atom],
            )

    if include_global_nodes:
        atom_global_edges = graph["atom", "to", "global_node"].edge_index.t().tolist()
        for src_atom, dst_global in atom_global_edges:
            if src_atom in atom_to_local and dst_global in global_to_local:
                add_undirected_edge(
                    adjacency,
                    edges,
                    atom_to_local[src_atom],
                    global_to_local[dst_global],
                )

    return adjacency, edges, num_pocket_nodes, num_global_nodes


def connected_component_sizes(adjacency: list[set[int]]) -> list[int]:
    """Return the sizes of all connected components."""
    visited = set()
    sizes = []
    for start in range(len(adjacency)):
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            for neighbor in adjacency[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        sizes.append(size)
    return sizes


def biconnected_components_and_cut_nodes(
    adjacency: list[set[int]],
) -> tuple[list[set[int]], set[int]]:
    """Compute vertex-BCCs and cut nodes using Tarjan's DFS algorithm."""
    discovery = [-1] * len(adjacency)
    low = [-1] * len(adjacency)
    parent = [-1] * len(adjacency)
    edge_stack: list[tuple[int, int]] = []
    biconnected_components: list[set[int]] = []
    cut_nodes: set[int] = set()
    time = 0

    def pop_component(stop_edge: tuple[int, int] | None = None) -> None:
        component: set[int] = set()
        while edge_stack:
            edge = edge_stack.pop()
            component.update(edge)
            if stop_edge is not None and edge == stop_edge:
                break
        if component:
            biconnected_components.append(component)

    def dfs(node: int) -> None:
        nonlocal time
        discovery[node] = low[node] = time
        time += 1
        children = 0

        for neighbor in adjacency[node]:
            if discovery[neighbor] == -1:
                parent[neighbor] = node
                children += 1
                edge_stack.append((node, neighbor))
                dfs(neighbor)
                low[node] = min(low[node], low[neighbor])

                separates_child = low[neighbor] >= discovery[node]
                if parent[node] == -1 and children > 1:
                    cut_nodes.add(node)
                if parent[node] != -1 and separates_child:
                    cut_nodes.add(node)
                if separates_child:
                    pop_component((node, neighbor))
            elif neighbor != parent[node] and discovery[neighbor] < discovery[node]:
                low[node] = min(low[node], discovery[neighbor])
                edge_stack.append((node, neighbor))

    for node in range(len(adjacency)):
        if discovery[node] != -1:
            continue
        if not adjacency[node]:
            biconnected_components.append({node})
            discovery[node] = low[node] = time
            time += 1
            continue
        dfs(node)
        pop_component()

    return biconnected_components, cut_nodes


def separation_pairs(
    adjacency: list[set[int]], biconnected_components: list[set[int]]
) -> set[tuple[int, int]]:
    """Find 2-cuts inside BCCs, following the paper's separation-pair definition."""
    pairs: set[tuple[int, int]] = set()

    for component in biconnected_components:
        if len(component) < 4:
            continue
        for first, second in combinations(component, 2):
            remaining = component - {first, second}
            start = next(iter(remaining))
            visited = {start}
            stack = [start]
            while stack:
                node = stack.pop()
                for neighbor in adjacency[node] & remaining:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        stack.append(neighbor)
            if visited != remaining:
                pairs.add((min(first, second), max(first, second)))

    return pairs


def graph_connectivity(
    graph,
    selected_global_ids: list[int] | None = None,
    include_global_nodes: bool = True,
    compute_separation_pairs: bool = False,
) -> dict[str, int | float | bool]:
    adjacency, edges, num_pocket_nodes, num_global_nodes = (
        build_pocket_global_subgraph(
            graph,
            selected_global_ids,
            include_global_nodes=include_global_nodes,
        )
    )
    cc_sizes = connected_component_sizes(adjacency)
    blocks, cut_nodes = biconnected_components_and_cut_nodes(adjacency)
    bccs = [block for block in blocks if len(block) >= 3]
    bridges = [block for block in blocks if len(block) == 2]
    isolated_blocks = [block for block in blocks if len(block) == 1]
    two_cuts = separation_pairs(adjacency, bccs) if compute_separation_pairs else set()
    num_nodes = len(adjacency)

    return {
        "num_nodes": num_nodes,
        "num_pocket_nodes": num_pocket_nodes,
        "num_global_nodes": num_global_nodes,
        "num_edges": len(edges),
        "num_connected_components": len(cc_sizes),
        "is_connected": len(cc_sizes) == 1,
        "largest_cc_size": max(cc_sizes, default=0),
        "largest_cc_ratio": max(cc_sizes, default=0) / num_nodes if num_nodes else 0.0,
        "num_biconnected_components": len(bccs),
        "largest_bcc_size": max(map(len, bccs), default=0),
        "num_bridges": len(bridges),
        "num_isolated_nodes": len(isolated_blocks),
        "num_cut_nodes": len(cut_nodes),
        "num_cut_pocket_nodes": sum(node < num_pocket_nodes for node in cut_nodes),
        "num_cut_global_nodes": sum(node >= num_pocket_nodes for node in cut_nodes),
        "num_separation_pairs": len(two_cuts),
    }


def mean(values: Iterable[int | float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def summarize_dataset(
    dataset: BindingDataset,
    subgraph: str,
    global_mode: str,
    compute_separation_pairs: bool,
) -> dict[str, int | float]:
    per_subgraph = []
    for graph in dataset:
        if subgraph == "pocket":
            per_subgraph.append(
                graph_connectivity(
                    graph,
                    include_global_nodes=False,
                    compute_separation_pairs=compute_separation_pairs,
                )
            )
        elif global_mode == "all":
            per_subgraph.append(
                graph_connectivity(
                    graph, compute_separation_pairs=compute_separation_pairs
                )
            )
        else:
            for global_id in range(int(graph["global_node"].num_nodes)):
                per_subgraph.append(
                    graph_connectivity(
                        graph,
                        [global_id],
                        compute_separation_pairs=compute_separation_pairs,
                    )
                )

    num_subgraphs = len(per_subgraph)
    connected_graphs = sum(int(stats["is_connected"]) for stats in per_subgraph)
    graphs_with_cut_nodes = sum(stats["num_cut_nodes"] > 0 for stats in per_subgraph)

    averaged_fields = (
        "num_nodes",
        "num_pocket_nodes",
        "num_global_nodes",
        "num_edges",
        "num_connected_components",
        "largest_cc_ratio",
        "num_biconnected_components",
        "largest_bcc_size",
        "num_bridges",
        "num_isolated_nodes",
        "num_cut_nodes",
        "num_cut_pocket_nodes",
        "num_cut_global_nodes",
        "num_separation_pairs",
    )
    summary: dict[str, int | float] = {
        "num_protein_graphs": len(dataset),
        "num_subgraphs": num_subgraphs,
        "connected_graphs": connected_graphs,
        "connected_ratio": (
            connected_graphs / num_subgraphs if num_subgraphs else 0.0
        ),
        "graphs_with_cut_nodes": graphs_with_cut_nodes,
        "graphs_with_cut_nodes_ratio": (
            graphs_with_cut_nodes / num_subgraphs if num_subgraphs else 0.0
        ),
    }
    summary.update(
        {
            f"avg_{field}": mean(stats[field] for stats in per_subgraph)
            for field in averaged_fields
        }
    )
    return summary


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
        "--subgraph",
        choices=("pocket", "pocket-global"),
        default="pocket-global",
        help="Analyze pocket residues only, or pocket residues connected to globals.",
    )
    parser.add_argument(
        "--global-mode",
        choices=("all", "each"),
        default="all",
        help="Use all global nodes together, or evaluate one global node at a time.",
    )
    parser.add_argument(
        "--compute-separation-pairs",
        action="store_true",
        help="Also compute separation pairs (2-cuts); this is substantially slower.",
    )
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--force-reload", action="store_true")
    args = parser.parse_args()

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
        label=f"pocket_global_connectivity_{dataset_name}_{args.split}",
        n_jobs=args.n_jobs,
        random_rotations=False,
        global_node_subsample_size=1.0,
        sample_radius=False,
        force_reload=args.force_reload,
    )

    stats = summarize_dataset(
        dataset,
        args.subgraph,
        args.global_mode,
        compute_separation_pairs=args.compute_separation_pairs,
    )
    stats["dataset"] = dataset_name
    stats["split"] = args.split
    stats["global_mode"] = args.global_mode
    stats["subgraph"] = args.subgraph
    stats["computed_separation_pairs"] = args.compute_separation_pairs
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
