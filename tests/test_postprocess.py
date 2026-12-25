"""Check the paper settings passed by the patch and tile entry points."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run


class PostprocessTests(unittest.TestCase):
    def test_patch_and_tile_settings(self):
        for tile, threshold in [("", 0.25), ("CGJC_22_offset", 0.1)]:
            with self.subTest(tile=tile), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                gt = out / "catalog.json"
                gt.write_text('{"images": [{"id": 17, "file_name": "sample.png"}]}')
                for folder, ext in [("parcel_mask_viz", ".png"),
                                    ("ddim/edge_mask_recon", ".npy"),
                                    ("ddim/vertex_heatmap_recon", ".npy")]:
                    path = out / folder / tile
                    path.mkdir(parents=True)
                    (path / ("sample" + ext)).touch()

                with patch.object(run, "run") as invoke:
                    run.postprocess(out, tile, gt, workers=1)

                args = invoke.call_args.args
                self.assertEqual(args[args.index("--snap_mode") + 1], "global")
                self.assertIn("--disable_dense_ring_fallback", args)
                self.assertIn("--export_float", args)
                self.assertNotIn("--export_int", args)
                watershed = args if tile else invoke.call_args_list[-2].args
                self.assertEqual(watershed[watershed.index("--seed_threshold") + 1], threshold)
