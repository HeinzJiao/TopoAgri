#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Find local images that are not referenced by a COCO annotation file.

The script compares one image folder against the `images` section of a COCO
annotation JSON file, saves the extra local image names as a JSON list, and
can optionally copy those unused images into a separate directory before
deleting them from the original image folder.

Example:
    python data/find_unused_images_from_coco.py \
        --coco_json_file /path/to/train.json \
        --image_folder /path/to/images \
        --output_json /path/to/unused_images.json \
        --copy_unused_dir /path/to/unused_images
"""

import argparse
import json
import os
import shutil


VALID_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def load_coco_image_names(coco_json_file):
    with open(coco_json_file, "r", encoding="utf-8") as f:
        coco_data = json.load(f)
    return {image_info["file_name"] for image_info in coco_data.get("images", [])}


def list_local_image_names(image_folder):
    return sorted(
        file_name
        for file_name in os.listdir(image_folder)
        if os.path.splitext(file_name)[1].lower() in VALID_IMAGE_EXTS
    )


def find_unused_images(coco_json_file, image_folder):
    coco_image_names = load_coco_image_names(coco_json_file)
    local_image_names = list_local_image_names(image_folder)
    unused_image_names = [name for name in local_image_names if name not in coco_image_names]
    return unused_image_names, len(coco_image_names), len(local_image_names)


def copy_unused_images(image_folder, unused_image_names, copy_unused_dir):
    os.makedirs(copy_unused_dir, exist_ok=True)
    for file_name in unused_image_names:
        src = os.path.join(image_folder, file_name)
        dst = os.path.join(copy_unused_dir, file_name)
        shutil.copy2(src, dst)


def remove_unused_images(image_folder, unused_image_names):
    for file_name in unused_image_names:
        path = os.path.join(image_folder, file_name)
        if os.path.exists(path):
            os.remove(path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Find local images that are not referenced by a COCO annotation file."
    )
    parser.add_argument(
        "--coco_json_file",
        type=str,
        required=True,
        help="Path to the COCO annotation JSON file.",
    )
    parser.add_argument(
        "--image_folder",
        type=str,
        required=True,
        help="Directory containing local image files.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        required=True,
        help="Path to the output JSON file that stores an image-name list.",
    )
    parser.add_argument(
        "--copy_unused_dir",
        type=str,
        default=None,
        help="Optional directory for copying unused local images.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    unused_image_names, coco_count, local_count = find_unused_images(
        args.coco_json_file,
        args.image_folder,
    )

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(unused_image_names, f, ensure_ascii=False, indent=2)

    print(f"Images listed in COCO: {coco_count}")
    print(f"Local images in folder: {local_count}")
    print(f"Unused local images: {len(unused_image_names)}")
    print(f"Saved unused image-name list to: {args.output_json}")

    if args.copy_unused_dir is not None:
        copy_unused_images(args.image_folder, unused_image_names, args.copy_unused_dir)
        print(f"Copied unused images to: {args.copy_unused_dir}")
        remove_unused_images(args.image_folder, unused_image_names)
        print(f"Removed unused images from: {args.image_folder}")


if __name__ == "__main__":
    main()

    """
    python data/find_unused_images_from_coco.py \
        --coco_json_file ../iFLYTEK/annotations/train.json \
        --image_folder ../iFLYTEK/train/images \
        --output_json ../iFLYTEK/annotations/train_unused_local_images.json \
        --copy_unused_dir ../iFLYTEK/train/unused_images
    """
