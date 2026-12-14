#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate binary masks from COCO polygon annotations.

The script reads a COCO annotation JSON file, rasterizes polygon segmentations
into per-image binary masks, and writes one mask image per input image.

The implementation follows the existing ring handling logic in this repository:
the first polygon in one segmentation entry is treated as the exterior ring,
and any later polygons are treated as interior holes that are carved out from
the mask.

Example:
    python data/coco_to_mask.py \
        --coco_json_file /path/to/annotations.json \
        --mask_output_folder /path/to/output_masks
"""

import argparse
import json
import os

import cv2
import numpy as np


def rasterize_annotation_to_mask(mask, segmentation):
    if len(segmentation) == 0:
        return

    exterior = np.round(np.array(segmentation[0]).reshape((-1, 2))).astype(np.int32)
    cv2.fillPoly(mask, [exterior], 255)

    for interior in segmentation[1:]:
        interior_points = np.round(np.array(interior).reshape((-1, 2))).astype(np.int32)
        cv2.fillPoly(mask, [interior_points], 0)


def process_annotations(coco_json_file, mask_output_folder):
    os.makedirs(mask_output_folder, exist_ok=True)

    with open(coco_json_file, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    annotations_by_image = {}
    for annotation in coco_data.get("annotations", []):
        annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

    for image_info in coco_data.get("images", []):
        image_id = image_info["id"]
        file_name = image_info["file_name"]
        stem = os.path.splitext(file_name)[0]
        height = int(image_info["height"])
        width = int(image_info["width"])

        mask = np.zeros((height, width), dtype=np.uint8)
        annotations = annotations_by_image.get(image_id, [])

        for annotation in annotations:
            segmentation = annotation.get("segmentation", [])
            if not isinstance(segmentation, list):
                raise ValueError(
                    f"Only polygon segmentations are supported. Found unsupported segmentation in image_id={image_id}."
                )
            rasterize_annotation_to_mask(mask, segmentation)

        mask_output_path = os.path.join(mask_output_folder, stem + ".png")
        cv2.imwrite(mask_output_path, mask)
        print(f"Saved mask: {mask_output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate binary masks from COCO polygon annotations."
    )
    parser.add_argument(
        "--coco_json_file",
        type=str,
        required=True,
        help="Path to the COCO annotation JSON file.",
    )
    parser.add_argument(
        "--mask_output_folder",
        type=str,
        required=True,
        help="Directory for output binary mask images.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_annotations(
        coco_json_file=args.coco_json_file,
        mask_output_folder=args.mask_output_folder,
    )

    """
    Usage (Example):
    python data/coco_to_mask.py \
        --coco_json_file "./AI4SmallFarms_split_0.05/annotations/train.json" \
        --mask_output_folder "./AI4SmallFarms_split_0.05/train/parcel_masks"
    """
