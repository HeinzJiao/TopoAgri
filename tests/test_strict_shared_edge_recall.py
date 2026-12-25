#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check strict shared-edge length accounting on synthetic vector polygons."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.agricultural_parcel_extraction import eval_strict_shared_edge_recall as strict


def rect(x0, x1, height=10):
    return [x0, 0, x1, 0, x1, height, x0, height]


def annotations(rings):
    return [dict(id=i + 10, image_id=0, segmentation=[r]) for i, r in enumerate(rings)]


GT = [rect(0, 10), rect(10, 20)]


class StrictSERTest(unittest.TestCase):
    def measure(self, rings, gt=GT):
        _, counts, edges, _ = strict.evaluate_image(
            (None, 0, annotations(gt), annotations(rings)), compare_legacy=True)
        self.assertEqual(len(edges), 1)
        return strict.metrics(counts), edges[0]

    def test_exact(self):
        metrics, edge = self.measure(GT)
        for field in ("MBLR_pct", "SER_matched_pct", "SER_pct", "legacy_ser_pct"):
            self.assertEqual(metrics[field], 100)
        self.assertTrue(metrics["identity_verified"])
        self.assertEqual((edge["pred_id_i"], edge["pred_id_j"]), (10, 11))
        self.assertIsNone(edge["failure_reason"])

    def test_gap(self):
        metrics, edge = self.measure([rect(0, 9.875), rect(10.125, 20)])
        self.assertEqual(metrics["SER_pct"], 0)
        self.assertEqual(metrics["legacy_ser_pct"], 100)
        self.assertEqual(edge["failure_reason"], "no predicted shared edge")

    def test_point_contact(self):
        _, edge = self.measure([rect(0, 10), [11, 0, 20, 0, 20, 10, 11, 10, 10, 5]])
        self.assertTrue(edge["both_matched"])
        self.assertEqual(edge["pred_shared_length"], 0)
        self.assertEqual(edge["recalled_length"], 0)

    def test_unmatched(self):
        metrics, edge = self.measure([GT[0]])
        self.assertEqual(edge["failure_reason"], "unmatched")
        self.assertIsNone(edge["pred_id_j"])
        self.assertIsNone(edge["pred_shared_length"])
        self.assertIsNone(metrics["SER_matched_pct"])
        self.assertIsNone(metrics["identity_verified"])
        self.assertEqual(metrics["SER_pct"], 0)

    def test_misalignment(self):
        metrics, edge = self.measure([rect(0, 12.125), rect(12.125, 20)])
        self.assertEqual(edge["pred_shared_length"], 10)
        self.assertEqual(edge["failure_reason"], "misalignment")
        self.assertEqual(metrics["SER_pct"], 0)

    def test_partial(self):
        metrics, edge = self.measure([GT[0], [10, 0, 20, 0, 20, 10, 11, 10, 11, 4, 10, 4]])
        self.assertEqual(edge["pred_shared_length"], 4)
        self.assertEqual(edge["recalled_length"], 6)
        self.assertEqual(metrics["SER_pct"], 60)

    def test_mixed_intersection_keeps_only_lines(self):
        # A separate point at y=9 must contribute no buffer to the recalled length.
        _, edge = self.measure([GT[0], [10, 0, 20, 0, 20, 10, 11, 10, 10, 9, 11, 8, 11, 4, 10, 4]])
        self.assertEqual(edge["pred_shared_length"], 4)
        self.assertEqual(edge["recalled_length"], 6)

    def test_invalid_hole_and_short_edge(self):
        invalid = dict(id=99, image_id=0, segmentation=[GT[0], [0, 1, 2]])
        anns = [invalid, *annotations(GT)]
        _, c, edges, excluded = strict.evaluate_image((None, 0, anns, anns))
        self.assertEqual((c["excluded_gt"], c["excluded_pred"]), (1, 1))
        self.assertEqual([x["id"] for x in excluded], [99, 99])
        self.assertEqual(edges[0]["pred_id_i"], 10)
        short = annotations([rect(0, 10, 4.99), rect(10, 20, 4.99)])
        _, c, edges, _ = strict.evaluate_image((None, 0, short, short))
        self.assertFalse(edges)
        self.assertIsNone(strict.metrics(c)["SER_pct"])

    def test_island_shares_hole_boundary(self):
        hole = [2.25, 2, 8.25, 2, 8.25, 8, 2.25, 8]
        anns = annotations([rect(0, 10), hole])
        anns[0]["segmentation"].append(hole)
        _, c, edges, _ = strict.evaluate_image((None, 0, anns, anns))
        self.assertEqual(len(edges), 1)
        self.assertEqual((c["gt_length"], c["recalled_length"]), (24, 24))

    def test_cli_patch_tile_micro(self):
        script = Path(strict.__file__)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            gt, pred = root / "gt", root / "pred"
            gt.mkdir()
            pred.mkdir()
            partial = [GT[0], [10, 0, 20, 0, 20, 10, 11, 10, 11, 4, 10, 4]]
            for name, height, predicted in (("a", 10, partial), ("b", 20, [])):
                anns = annotations([rect(0, 10, height), rect(10, 20, height)])
                (gt / f"{name}.json").write_text(json.dumps(dict(images=[{"id": 0}], annotations=anns)))
                (pred / f"{name}.json").write_text(json.dumps(annotations(predicted)))
            for mode, args in (
                ("patch", ["--gt-file", gt / "a.json", "--dt-file", pred / "a.json"]),
                ("tiles", ["--gt-dir", gt, "--pred-dir", pred, "--places", "a", "b", "--workers", "2"]),
            ):
                out = root / mode
                result = subprocess.run([sys.executable, "-B", script, *args, "--output", out, "--compare-legacy"],
                               check=True, capture_output=True)
                summary = json.loads((out / "summary.json").read_text())
                self.assertAlmostEqual(summary["MBLR_pct"], 100 if mode == "patch" else 100 / 3)
                self.assertEqual(summary["SER_pct"], 60 if mode == "patch" else 20)
                self.assertEqual(summary["SER_matched_pct"], 60)
                self.assertTrue(summary["identity_verified"])
                self.assertEqual(json.loads(result.stdout), summary)
                expected = {"MBLR_pct", "SER_matched_pct", "SER_pct", "legacy_ser_pct"}
                for record in [summary, *(json.loads(line) for line in (out / "per_image.jsonl").read_text().splitlines())]:
                    self.assertEqual({k for k in record if k.endswith("_pct")}, expected)
                rows = [json.loads(line) for line in (out / "per_edge.jsonl").read_text().splitlines()]
                self.assertEqual([r["tile"] for r in rows], [None] if mode == "patch" else ["a", "b"])


if __name__ == "__main__":
    unittest.main()
