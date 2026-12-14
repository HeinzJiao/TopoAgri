#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check exported polygon topology on synthetic COCO rings.

Run with python -m unittest tests.test_vector_topology_audit.
"""

import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from math import nextafter
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

from scripts.agricultural_parcel_extraction import audit_vector_topology as audit


def box(x0, y0, x1, y1):
    return [x0, y0, x1, y0, x1, y1, x0, y1]


class TopologyTest(unittest.TestCase):
    def check_image(self, *segments):
        annotations = [(i, {"segmentation": s}) for i, s in enumerate(segments)]
        return audit.audit_image((0, 42, annotations, None))

    def test_shared_edge_and_gap(self):
        image, _, pairs, _ = self.check_image(
            [box(0, 0, 1, 1)], [box(1, 0, 2, 1)], [box(3, 0, 4, 1)])
        self.assertFalse(pairs)
        self.assertEqual(image["vector_ir"], 0)
        if audit.COVERAGE:
            self.assertTrue(image["coverage_valid"])
            self.assertEqual(image["coverage_invalid_edge_segments"], 0)

    @unittest.skipUnless(audit.COVERAGE, "GEOS coverage checks unavailable")
    def test_narrow_gap_with_gap_width_zero(self):
        image, _, pairs, _ = self.check_image(
            [box(0, 0, 1, 1)], [box(1 + 1e-8, 0, 2, 1)])
        self.assertTrue(image["coverage_valid"])
        self.assertEqual(image["coverage_invalid_edge_segments"], 0)
        self.assertFalse(pairs)
        self.assertEqual(image["vector_ir"], 0)

    def test_sub_ulp_area_difference(self):
        left = nextafter(1.0, 0.0)
        image, _, pairs, _ = self.check_image([box(0, 0, 1, 1)], [box(left, 0, 2, 1)])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["area"], 1 - left)
        self.assertEqual(image["vector_ir"], (1 - left) / 2)
        if audit.COVERAGE:
            self.assertFalse(image["coverage_valid"])
            self.assertGreater(image["coverage_invalid_edge_segments"], 0)

    def test_holes_containment_and_triple_overlap(self):
        shell, hole, inner = box(0, 0, 8, 8), box(2, 2, 6, 6), box(3, 3, 5, 5)
        image, _, pairs, _ = self.check_image([shell, hole], [inner])
        self.assertFalse(pairs)
        self.assertEqual(image["valid_subset_union_area"], 52)
        image, _, pairs, _ = self.check_image([shell], [hole], [inner])
        self.assertEqual(len(pairs), 3)
        self.assertEqual(image["overlap_footprint_area"], 16)
        self.assertEqual(image["pair_area_sum"], 24)
        self.assertEqual(image["vector_ir"], 20 / 64)

    def test_invalid_rings_and_partial_results(self):
        image, polygons, pairs, _ = self.check_image(
            [[0, 0, 2, 2, 0, 2, 2, 0]], [box(0, 0, 4, 4), [0, 0, 1]],
            [box(0, 0, 4, 4)], [box(1, 1, 2, 2)], [[0, 0, 1, 0, 2, 0]])
        self.assertEqual(image["invalid_polygons"], 3)
        self.assertTrue(polygons[0]["self_intersection"])
        self.assertTrue(polygons[1]["ring_issues"])
        self.assertTrue(polygons[4]["degenerate"])
        self.assertEqual(len(pairs), 1)
        self.assertIsNone(image["vector_ir"])
        self.assertIsNone(image["coverage_valid"])
        self.assertEqual(image["valid_subset_vector_ir"], 1 / 16)

    @unittest.skipUnless(audit.COVERAGE, "GEOS coverage checks unavailable")
    def test_nonmatching_shared_edge(self):
        image, polygons, pairs, _ = self.check_image(
            [box(0, 0, 1, 2)], [[1, 0, 2, 0, 2, 2, 1, 2, 1, 1]])
        self.assertFalse(pairs)
        self.assertEqual(image["vector_ir"], 0)
        self.assertFalse(image["coverage_valid"])
        self.assertTrue(all(p["valid"] and p["coverage_invalid_edges"] for p in polygons))
        self.assertEqual(image["coverage_invalid_edge_polygons"], 2)
        self.assertEqual(image["coverage_invalid_edge_segments"], 3)

    def test_empty(self):
        image, _, _, _ = self.check_image()
        self.assertEqual(image["polygons"], 0)
        self.assertIsNone(image["vector_ir"])

    def test_tile_files_with_reused_image_ids(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            pred, output = root / "pred", root / "report"
            pred.mkdir()
            parcel = dict(image_id=0, segmentation=[box(0, 0, 4, 4)])
            offset_parcel = dict(parcel, source_stem="b_offset")
            for name, records in (("a", [parcel, parcel]), ("b", [offset_parcel]), ("c", [])):
                (pred / f"{name}.json").write_text(json.dumps(records))
            with self.assertRaisesRegex(FileNotFoundError, "missing_tile"):
                audit.run(pred, None, output, 1, ["a", "missing_tile"])
            summary = audit.run(pred, None, output, 2, ["a", "b", "c"])
            self.assertEqual(summary["images"], 3)
            self.assertEqual(summary["empty_images"], 1)
            self.assertEqual(summary["overlap_pairs"], 1)
            self.assertEqual(summary["vector_ir"], 0.5)
            images = json.loads((output / "per_image.json").read_text())
            self.assertEqual([(i["tile"], i["image_id"]) for i in images],
                             [("a", 0), ("b", 0), ("c", None)])
            pair, = json.loads((output / "overlapping_pairs.json").read_text())
            self.assertEqual(pair["tile"], "a")

    def test_outside_hole_and_unavailable_coverage(self):
        with patch.object(audit, "COVERAGE", False):
            image, rows, _, _ = self.check_image([box(0, 0, 2, 2), box(4, 4, 5, 5)])
        self.assertIn("outside", rows[0]["reason"].lower())
        self.assertEqual(image["invalid_polygons"], 1)
        self.assertIsNone(image["coverage_invalid_edge_polygons"])
        self.assertIsNone(image["coverage_invalid_edge_segments"])

    def test_reports_include_empty_images_and_cases(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            pred, manifest, output = root / "pred.json", root / "images.json", root / "report"
            records = [dict(image_id=1, id=31, segmentation=[box(0, 0, 4, 4)]),
                       dict(image_id=1, id=32, segmentation=[box(1, 1, 2, 2)]),
                       dict(image_id=2, segmentation=[[0, 0, 2, 2, 0, 2, 2, 0]])]
            original = json.dumps(records)
            pred.write_text(original)
            manifest.write_text(json.dumps({"images": [{"id": i} for i in (1, 2, 3)]}))
            summary = audit.run(pred, manifest, output, 1)
            self.assertEqual(pred.read_text(), original)
            self.assertIsNone(summary["vector_ir"])
            self.assertEqual(summary["valid_subset_vector_ir"], 1 / 16)
            self.assertEqual(summary["images_with_findings"], 2)
            self.assertEqual(summary["empty_images"], 1)
            if audit.COVERAGE:
                self.assertEqual(summary["coverage_valid_images"], 1)
                self.assertEqual(summary["coverage_invalid_images"], 1)
                self.assertEqual(summary["coverage_unevaluable_images"], 1)
                self.assertEqual(summary["coverage_validity_rate"], 1 / 3)
                self.assertGreater(summary["coverage_invalid_edge_segments"], 0)
            else:
                self.assertIsNone(summary["coverage_validity_rate"])
                self.assertEqual(summary["coverage_unevaluable_images"], 3)
            self.assertEqual(summary, json.loads((output / "summary.json").read_text()))
            for name, count in (("per_image", 3), ("per_polygon", 3), ("overlapping_pairs", 1)):
                data = json.loads((output / f"{name}.json").read_text())
                self.assertEqual(len(data), count)
                with (output / f"{name}.csv").open(newline="") as file:
                    self.assertEqual(len(list(csv.DictReader(file))), count)
                for row in data:
                    for key, path in row.items():
                        if key.endswith("view") and path:
                            ElementTree.parse(output / path)
            self.assertEqual(data[0]["polygon_id_a"], 31)
            self.assertEqual(data[0]["geometry"]["type"], "Polygon")
