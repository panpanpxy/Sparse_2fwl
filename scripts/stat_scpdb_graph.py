#!/usr/bin/env python
"""Report residue-level protein graph statistics before model input.

Only the protein residue graph is counted:
- nodes: ``graph["atom"]`` nodes, which are residue-level nodes in this repo
- edges: ``graph["atom", "to", "atom"].edge_index`` only
- global-node edges are intentionally ignored

``connectivity`` below is the model-visible directed average degree:
total atom-to-atom edges / total residue nodes.
"""

from __future__ import annotations

import argparse
import json
import sys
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
    "pdbbing": "pdbbind2020",
    "pdbbind2020": "pdbbind2020",
}


def normalize_dataset_name(dataset: str) -> str:
    try:
        return DATASET_ALIASES[dataset.lower()]
    except KeyError as exc:
        valid = ", ".join(sorted(DATASET_ALIASES))
        raise ValueError(f"Unknown dataset '{dataset}'. Valid names: {valid}") from exc


def load_complex_ids(dataset_path: Path, dataset: str, split: str) -> list[str]:
    """Load complex ids with the same split files used by the datamodules."""
    split_dir = dataset_path / "splits"

    if dataset == "sc-pdb":
        return load_scpdb_ids(split_dir, split)
    if dataset in {"coach420", "holo4k"}:
        if split not in {"auto", "test", "all"}:
            raise ValueError(f"{dataset} only has a test split.")
        return (split_dir / f"test_ids_{dataset}").read_text().splitlines()
    if dataset == "pdbbind2020":
        return load_pdbbind_ids(split_dir, split)

    raise ValueError(f"Unsupported dataset: {dataset}")


def load_scpdb_ids(split_dir: Path, split: str) -> list[str]:
    """Load scPDB ids and apply the same blacklist/leakage filters as training."""
    if split in {"auto", "all"}:
        ids = []
        for name in ("train", "valid"):
            ids_path = split_dir / f"{name}_ids_scpdb"
            ids.extend(ids_path.read_text().splitlines())
    elif split in {"train", "valid"}:
        ids_path = split_dir / f"{split}_ids_scpdb"
        ids = ids_path.read_text().splitlines()
    elif split == "test":
        ids_path = split_dir / "test_ids_sc-pdb_pdbbind2020"
        ids = ids_path.read_text().splitlines()
    else:
        raise ValueError("sc-pdb split must be one of: auto, train, valid, test, all")

    blacklist = set(load_if_exists(split_dir / "scPDB_blacklist.txt"))
    leakage = set(load_if_exists(split_dir / "scPDB_leakage.txt"))
    blocked = blacklist | leakage

    return [complex_id for complex_id in ids if complex_id not in blocked]


def load_pdbbind_ids(split_dir: Path, split: str) -> list[str]:
    """Load PDBBind2020 ids from train/valid/test split files."""
    split_names = ("train", "valid", "test") if split in {"auto", "all"} else (split,)
    if any(name not in {"train", "valid", "test"} for name in split_names):
        raise ValueError("pdbbind2020 split must be one of: auto, train, valid, test, all")

    ids = []
    for name in split_names:
        ids_path = split_dir / f"{name}_ids_pdbbind2020"
        ids.extend(ids_path.read_text().splitlines())
    return ids


def is_weakly_connected(num_nodes: int, edge_index: torch.Tensor) -> bool:
    """Check connectivity after treating atom-to-atom edges as undirected."""
    if num_nodes <= 1:
        return True

    parent = list(range(num_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for src, dst in edge_index.t().tolist():
        union(src, dst)

    root = find(0)
    return all(find(i) == root for i in range(num_nodes))


def summarize_dataset(dataset: BindingDataset) -> dict[str, float | int]:
    num_nodes_per_graph = []
    num_edges_per_graph = []
    connected_graphs = 0

    for graph in dataset:
        num_nodes = int(graph["atom"].num_nodes)
        edge_index = graph["atom", "to", "atom"].edge_index
        num_edges = int(edge_index.shape[1])

        num_nodes_per_graph.append(num_nodes)
        num_edges_per_graph.append(num_edges)
        connected_graphs += int(is_weakly_connected(num_nodes, edge_index))

    num_graphs = len(num_nodes_per_graph)
    num_nodes = sum(num_nodes_per_graph)
    num_edges = sum(num_edges_per_graph)

    return {
        "num_graphs": num_graphs,
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "avg_nodes": num_nodes / num_graphs if num_graphs else 0.0,
        "avg_edges": num_edges / num_graphs if num_graphs else 0.0,
        "connectivity": num_edges / num_nodes if num_nodes else 0.0,
        "connected_graphs": connected_graphs,
        "connected_ratio": connected_graphs / num_graphs if num_graphs else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Path to one dataset root. Defaults to --data-root/--dataset.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/data"),
        help="Path containing sc-pdb, coach420, holo4k, and pdbbind2020 folders.",
    )
    parser.add_argument(
        "--dataset",
        default="sc-pdb",
        help="Dataset name: sc-pdb, coach420, holo4k, pdbbind2020. "
        "Aliases pdbbind and pdbbing are accepted.",
    )
    parser.add_argument(
        "--split",
        choices=("auto", "train", "valid", "test", "all"),
        default="auto",
        help="Split to summarize. auto/all uses train+valid for sc-pdb, "
        "test for coach420/holo4k, and train+valid+test for pdbbind2020.",
    )
    parser.add_argument("--max-neighbours", type=int, default=10)
    parser.add_argument("--neigh-dist-cutoff", type=float, default=10.0)
    parser.add_argument("--num-global-nodes", type=int, default=8)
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
        label=f"stats_{dataset_name}_{args.split}",
        n_jobs=args.n_jobs,
        random_rotations=False,
        global_node_subsample_size=1.0,
        sampling_strategy="fibonacci",
        sample_radius=False,
        force_reload=args.force_reload,
    )

    stats = summarize_dataset(dataset)
    stats["dataset"] = dataset_name
    stats["split"] = args.split
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
