#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate vertex alignment with the line segments of a dense boundary graph.

Read per-image JSON vertex and edge lists and report V2B at each distance threshold.
Example: python eval_vertex_to_graph_boundary.py --vertex-dir /path/to/vertices
    --graph-dir /path/to/graphs --deltas 2 4 6 --workers 4
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm


def load_coordinates(path, item_shape):
    with path.open(encoding="utf-8-sig") as stream:
        coordinates = np.asarray(json.load(stream), dtype=np.float64)
    if coordinates.shape == (0,):
        return coordinates.reshape((0, *item_shape))
    if coordinates.shape[1:] != item_shape or not np.isfinite(coordinates).all():
        raise ValueError(f"Expected finite coordinates with item shape {item_shape}: {path}")
    return coordinates


def nearest_segment_distances(vertices, edges):
    if not len(vertices) or not len(edges):
        return np.full(len(vertices), np.inf)
    starts = edges[:, 0]
    vectors = edges[:, 1] - starts
    length_squared = np.einsum("ij,ij->i", vectors, vectors)
    if (length_squared == 0).any():
        raise ValueError("Boundary graph contains a zero-length edge")

    tree = cKDTree(starts + 0.5 * vectors)
    midpoint_distance, _ = tree.query(vertices)
    # A closer segment's midpoint is at most half its length farther away.
    radius = np.nextafter(midpoint_distance + 0.5 * np.sqrt(length_squared.max()), np.inf)
    candidates = tree.query_ball_point(vertices, radius)
    vertex_ids = np.repeat(np.arange(len(vertices)), [len(indices) for indices in candidates])
    edge_ids = np.concatenate(candidates).astype(np.intp, copy=False)

    offsets = vertices[vertex_ids] - starts[edge_ids]
    directions = vectors[edge_ids]
    fraction = np.einsum("ij,ij->i", offsets, directions) / length_squared[edge_ids]
    residuals = offsets - np.clip(fraction, 0.0, 1.0)[:, None] * directions
    nearest_squared = np.full(len(vertices), np.inf)
    np.minimum.at(nearest_squared, vertex_ids, np.einsum("ij,ij->i", residuals, residuals))
    return np.sqrt(nearest_squared)


def evaluate_patch(paths, deltas):
    vertex_path, graph_path = paths
    vertices = load_coordinates(vertex_path, (2,))
    edges = load_coordinates(graph_path, (2, 2))
    distances = nearest_segment_distances(vertices, edges)
    hits = np.count_nonzero(distances[:, None] <= deltas, axis=0)
    return len(vertices), len(edges), hits


def main():
    parser = argparse.ArgumentParser(description="Evaluate vertices against dense graph line segments.")
    parser.add_argument("--vertex-dir", required=True, type=Path, help="Directory of per-image vertex JSON lists.")
    parser.add_argument("--graph-dir", required=True, type=Path, help="Directory of matching dense edge JSON lists.")
    parser.add_argument("--deltas", nargs="+", type=float, default=[2, 4, 6], help="Distance thresholds in pixels.")
    parser.add_argument("--workers", type=int, default=4, help="Number of CPU worker processes.")
    args = parser.parse_args()
    deltas = np.asarray(args.deltas)
    if args.workers < 1 or not np.isfinite(deltas).all() or (deltas < 0).any():
        parser.error("Expected --workers >= 1 and finite, nonnegative --deltas.")

    vertex_files = {path.stem: path for path in args.vertex_dir.glob("*.json") if path.is_file()}
    graph_files = {path.stem: path for path in args.graph_dir.glob("*.json") if path.is_file()}
    common = vertex_files.keys() & graph_files.keys()
    missing_vertices = sorted(graph_files.keys() - vertex_files.keys())
    missing_graphs = sorted(vertex_files.keys() - graph_files.keys())
    print(f"Vertex files: {len(vertex_files)} | Graph files: {len(graph_files)} | Matched: {len(common)}")
    if not common or missing_vertices or missing_graphs:
        parser.error(f"Missing vertex JSONs: {len(missing_vertices)}, e.g. {missing_vertices[:5]}; "
                     f"missing graph JSONs: {len(missing_graphs)}, e.g. {missing_graphs[:5]}. "
                     "Expected identical nonempty filename-stem sets.")

    pairs = [(vertex_files[stem], graph_files[stem]) for stem in sorted(common)]
    evaluate = partial(evaluate_patch, deltas=deltas)
    workers = min(args.workers, len(pairs))
    with (ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as pool:
        results = pool.map(evaluate, pairs) if pool else map(evaluate, pairs)
        patch_counts = list(tqdm(results, total=len(pairs), desc="Vertex alignment", unit="img"))

    vertex_counts, edge_counts, hits = zip(*patch_counts)
    vertex_counts = np.asarray(vertex_counts)
    has_vertices = vertex_counts > 0
    if not has_vertices.any():
        parser.error("V2B is undefined because no predicted vertices were found.")
    hits = np.stack(hits)
    macro = (hits[has_vertices] / vertex_counts[has_vertices, None]).mean(axis=0)
    micro = hits.sum(axis=0) / vertex_counts.sum()
    print(f"Images: {len(pairs)} | Vertices: {vertex_counts.sum()} | "
          f"Empty vertex images: {np.count_nonzero(~has_vertices)} | Empty graphs: {edge_counts.count(0)}")
    print("Aggregation (%)\t" + "\t".join(f"V2B@{d:g}" for d in deltas) + "\tAvg@{" +
          ",".join(f"{d:g}" for d in deltas) + "}")
    for label, values in (("Macro over images", macro), ("Micro over vertices", micro)):
        print(label + "\t" + "\t".join(f"{100 * value:.4f}" for value in (*values, values.mean())))


if __name__ == "__main__":
    main()
