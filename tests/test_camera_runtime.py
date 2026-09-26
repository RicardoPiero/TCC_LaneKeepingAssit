import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import camera_main
from segformer_runtime import pipeline_control as runtime
from segformer_runtime.huateng_camera import Frame


def synthetic_mask(model, image, size, *_):
    width, height = size
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.line(mask, (width // 4, 0), (width // 4, height - 1), 255, 4)
    cv2.line(mask, (3 * width // 4, 0), (3 * width // 4, height - 1), 255, 4)
    return mask


class FakeCapture:
    def __init__(self, count=2, fail_at=None):
        self.serials = ['A', 'B'][:count]
        self.started_at, self.fps, self.cycles = 0.0, 30.0, 0
        self.closed, self.fail_at = False, fail_at

    def read(self):
        self.cycles += 1
        if self.cycles == self.fail_at:
            raise RuntimeError('camera desconectada')
        return [Frame(np.full((6, 8, 3), 80 + i * 40, np.uint8), self.cycles,
                      self.cycles / 30) for i in range(len(self.serials))]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True


class CameraRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.config = self.folder / 'camera.json'
        self.config.write_text(json.dumps({
            'roi': {'top_left': [0, 0], 'top_right': [8, 0],
                    'bottom_left': [0, 6], 'bottom_right': [8, 6]},
            'bev': {'width': 96, 'height': 128},
            'clahe': {'clip_limit': 2, 'grid_size': 4},
        }))
        self.bundle = (object(), [0, 0, 0], [1, 1, 1], 'cpu')

    def args(self, count=2):
        args = camera_main.build_parser().parse_args([
            '--camera-count', str(count), '--config', str(self.config),
            '--no-display', '--max-frames', '3', '--eval-width', '96', '--eval-height', '128',
            '--export-dataset', str(self.folder / 'results.csv'),
        ])
        if count == 2:
            args.slave_config = str(self.config)
        return args

    def test_dual_runtime_processes_both_with_independent_state_and_csv(self):
        args, capture, processors = self.args(), FakeCapture(), []
        args.slave_target = 'left'
        original = runtime.FrameProcessor
        def make_processor(*a, **kw):
            item = original(*a, **kw, infer_fn=synthetic_mask)
            processors.append(item)
            return item
        with patch.object(camera_main, 'open_capture', return_value=capture), \
             patch.object(runtime, 'load_shared_model', return_value=self.bundle) as loader, \
             patch.object(runtime, 'FrameProcessor', side_effect=make_processor), redirect_stdout(io.StringIO()):
            camera_main.run(args)
        loader.assert_called_once()
        self.assertTrue(capture.closed)
        self.assertEqual(capture.cycles, 3)
        self.assertEqual([p.processed_frames for p in processors], [3, 3])
        self.assertIs(processors[0].model, processors[1].model)
        self.assertIsNot(processors[0].tracker, processors[1].tracker)
        self.assertIsNot(processors[0].controller, processors[1].controller)
        for label, target in [('master', 'center'), ('slave', 'left')]:
            with (self.folder / f'results_{label}.csv').open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 3)
            self.assertEqual([r['frame'] for r in rows], ['0', '1', '2'])
            self.assertTrue(all(r['target'] == target for r in rows))
            self.assertTrue(all(r['target_available'] == '1' for r in rows))

    def test_acquisition_failure_closes_runtime_resources(self):
        args, capture, processors = self.args(), FakeCapture(fail_at=2), []
        original = runtime.FrameProcessor
        def make_processor(*a, **kw):
            item = original(*a, **kw, infer_fn=synthetic_mask)
            processors.append(item)
            return item
        with patch.object(camera_main, 'open_capture', return_value=capture), \
             patch.object(runtime, 'load_shared_model', return_value=self.bundle), \
             patch.object(runtime, 'FrameProcessor', side_effect=make_processor), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'desconectada'):
                camera_main.run(args)
        self.assertTrue(capture.closed)
        self.assertTrue(all(p.dataset_file is None for p in processors))
        self.assertEqual([p.processed_frames for p in processors], [1, 1])

    def test_roi_override_does_not_leak_to_slave(self):
        args = self.args()
        args.roi_top_left = [1, 2]
        slave = camera_main._stream_args(args, 1)
        self.assertEqual(args.roi_top_left, [1, 2])
        self.assertIsNone(slave.roi_top_left)
        self.assertEqual(slave.config, args.slave_config)

    def test_resize_and_mono_conversion_produce_bgr_for_lkas(self):
        args = self.args(count=1)
        args.camera_width, args.camera_height = 16, 12
        frame = Frame(np.ones((6, 8), np.uint8), 0, 0)
        result = camera_main._prepare_batch([frame], args)
        self.assertEqual(result[0].image.shape, (12, 16, 3))
        self.assertEqual(frame.image.shape, (6, 8))

    def test_dual_requires_slave_calibration(self):
        parser = camera_main.build_parser()
        args = self.args()
        args.slave_config = None
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            camera_main._validate_args(parser, args)

    def test_listing_does_not_load_runtime_or_model(self):
        with patch.object(camera_main, 'list_cameras', return_value=[(0, 'Huateng', 'A')]), \
             patch.object(camera_main, 'build_parser', side_effect=AssertionError('runtime imported')), \
             redirect_stdout(io.StringIO()) as out:
            camera_main.main(['--list-cameras'])
        self.assertIn('SN=A', out.getvalue())

    def test_video_path_and_webcam_defaults_are_explicit(self):
        parser = camera_main.build_parser()
        self.assertEqual(parser.parse_args([]).camera_backend, 'huateng')
        args = self.args(count=1)
        args.video_path = 'video.mp4'
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            camera_main._validate_args(parser, args)
        self.assertEqual(camera_main._output_for_camera('video.mp4', 'master', 1), 'video.mp4')


if __name__ == '__main__':
    unittest.main()
