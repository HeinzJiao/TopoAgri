#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export the dense V2 boundary graph for each NumPy region-label map.

Each JSON file contains a list of unit segments in [[x0, y0], [x1, y1]] format.
Example: python extract_dense_shared_graph.py /path/to/region_label_maps
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from polygonize_utils import build_global_segments


def main():
    parser = argparse.ArgumentParser(description="Export dense shared graphs from region-label maps.")
    parser.add_argument("label_dir", type=Path, help="Directory containing 2D integer label maps (.npy).")
    args = parser.parse_args()

    label_dir = args.label_dir.resolve()
    files = sorted(path for path in label_dir.glob("*.npy") if path.is_file())
    if not files:
        parser.error(f"No .npy files found in {label_dir}")

    output_dir = label_dir.parent / "dense_shared_graphs"
    output_dir.mkdir(exist_ok=True)
    for path in tqdm(files, desc="Extracting dense shared graphs", unit="img"):
        labels = np.load(path, allow_pickle=False)
        if labels.ndim != 2 or not labels.size or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"Expected a nonempty 2D integer label map: {path}")
        segments = build_global_segments(labels, include_frame=True)
        output_path = output_dir / path.with_suffix(".json").name
        output_path.write_text(json.dumps(segments, separators=(",", ":")) + "\n", encoding="utf-8")

    print(f"Saved {len(files)} graphs to {output_dir}")


if __name__ == "__main__":
    main()
