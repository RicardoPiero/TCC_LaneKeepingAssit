import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from segformer_runtime.interface import VisionWindow, automatic_csv_path, WIDTH, HEIGHT
from segformer_runtime.pipeline import _open_dataset_writer
from segformer_runtime.setpoint import calculate_target_guidance, convert_error_px_to_m
from segformer_runtime.training import lane_mask, paired_paths, save_pair


class VisionInterfaceTests(unittest.TestCase):
    def test_positions_and_error_for_all_targets(self):
        left, right = SimpleNamespace(x_base=80), SimpleNamespace(x_base=380)
        vehicle_px = 240.0
        vehicle_m = convert_error_px_to_m(vehicle_px-left.x_base, left.x_base, right.x_base)
        for target in ("left", "center", "right"):
            error, target_px, _ = calculate_target_guidance(left, right, 480, target=target)
            target_m = convert_error_px_to_m(target_px-left.x_base, left.x_base, right.x_base)
            error_m = convert_error_px_to_m(error, left.x_base, right.x_base)
            self.assertAlmostEqual(error_m, vehicle_m-target_m)

    def test_dashboard_render_without_display(self):
        # Nao abre janela grafica para testar a composicao do painel.
        win = VisionWindow.__new__(VisionWindow)
        win.buttons = {}
        image = np.zeros((600, 480, 3), np.uint8)
        data = dict(fps=4.2, source_fps=30.0, target="center", frame=1,
                    target_x=210.0, vehicle_x=240.0, target_x_m=.5,
                    vehicle_x_m=.6, error_px=30.0, error_m=.1,
                    status="Medida estimada", paused=False)
        result = win.render(image, image, data)
        self.assertEqual(result.shape, (HEIGHT, WIDTH, 3))
        self.assertIn("close", win.buttons)
        self.assertIn("left", win.buttons)
        data.update(target_x=None, target_x_m=None, vehicle_x_m=None,
                    error_px=None, error_m=None)
        self.assertEqual(win.render(image, image, data).shape, result.shape)

    def test_csv_includes_metric_positions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.csv"
            handle, writer = _open_dataset_writer(str(path))
            try:
                writer.writerow(dict(target="center", target_x=220,
                                     vehicle_center_x=240, target_x_m=.5,
                                     vehicle_center_x_m=.6, error_m=.1))
            finally:
                handle.close()
            with path.open(newline="", encoding="utf-8") as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row["target_x"], "220")
            self.assertEqual(row["vehicle_center_x_m"], "0.6")
            self.assertIn("metric_fresh", row)
        self.assertNotEqual(automatic_csv_path(), automatic_csv_path())

    def test_annotation_and_pairs(self):
        image = np.zeros((50, 80, 3), np.uint8)
        mask = lane_mask(image.shape, {"left": [(10, 0), (10, 49)],
                                      "right": [(65, 0), (65, 49)]}, 3)
        self.assertEqual(mask[25, 10], 255)
        self.assertEqual(mask[25, 65], 255)
        self.assertEqual(mask[25, 40], 0)
        with tempfile.TemporaryDirectory() as folder:
            save_pair(folder, "train", image, mask)
            pairs = paired_paths(folder, "train")
            self.assertEqual(len(pairs), 1)
            self.assertEqual(len(paired_paths(folder, "val")), 0)
            loaded = cv2.imread(str(pairs[0][1]), cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(mask, loaded)


if __name__ == "__main__":
    unittest.main()
