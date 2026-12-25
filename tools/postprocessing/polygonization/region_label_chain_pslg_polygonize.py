#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Polygonize saved region labels by simplifying shared boundary chains before face extraction.

Example:
    python tools/postprocessing/polygonization/region_label_chain_pslg_polygonize.py --label_map_folder /path/to/labels \
        --vertex_json_folder /path/to/vertices --parcel_mask_folder /path/to/masks \
        --disable_dense_ring_fallback --export_float --out_coco_json /path/to/pred.json
"""

import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from edge_prob_watershed_chain_pslg_polygonize import add_chain_options, process_one_label_map
from parcel_graph import build_parser, polygonize_folder


def process_saved_labels(label_map_path, **options):
    labels = np.load(label_map_path, allow_pickle=False)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Expected a 2D integer region label map in {label_map_path}, "
                         f"got shape {labels.shape} and dtype {labels.dtype}.")
    return process_one_label_map(label_map=labels, **options)


def main():
    parser = build_parser("Simplify shared boundary chains in saved region label maps and export COCO polygons.")
    add_chain_options(parser)
    args = parser.parse_args()
    if args.disable_anchor_suppression:
        args.corner_eps = None
    process_image = partial(
        process_saved_labels,
        snap_mode=args.snap_mode,
        angle_thresh_deg=args.angle_thresh_deg,
        export_float=args.export_float,
    )
    polygonize_folder(args, process_image)


if __name__ == "__main__":
    main()
