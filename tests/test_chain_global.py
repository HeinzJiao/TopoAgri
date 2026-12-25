#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check the shared polygonizer with synthetic chains and fractional coordinates.

Run python -m unittest tests.test_chain_global from the repository root.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

post = Path(__file__).resolve().parents[1] / "tools" / "postprocessing"
sys.path[:0] = [str(post), str(post / "polygonization")]
from edge_prob_watershed_chain_pslg_polygonize import export_face, simplify_chain, snap_vertices


class ChainGlobalTests(unittest.TestCase):
    def test_closed_chain_requires_three_guides(self):
        points = [(0, 0), (4, 0), (4, 4), (0, 4)]
        self.assertEqual(simplify_chain(points, True, set(points[:2]), set(), 0.1,
                                        allow_dense_fallback=False), [])

    def test_nearest_node_only(self):
        nodes = np.array([[10, 10], [12, 10], [14, 10]])
        snapped = snap_vertices(np.array([[11.9, 10]]), nodes, 5, set(), 2)
        self.assertEqual(snapped, {(12, 10)})

    def test_fractional_geometry(self):
        face = Polygon([(1.25, 1.5), (5, 1.5), (5, 6), (1.25, 6)])
        result = export_face(face, np.ones((8, 8), dtype=np.uint8), 0, 4)
        self.assertEqual(result["segmentation"][0][:2], [1.25, 1.5])
        self.assertEqual(result["area"], face.area)
        self.assertEqual(result["bbox"], [1.25, 1.5, 3.75, 4.5])
