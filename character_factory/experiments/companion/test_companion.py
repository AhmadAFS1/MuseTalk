"""Run with the worker's MuseTalk dependencies, no checkpoint downloads or generation."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pauses import gate
from track import geometry
from video import colour_report, decode, encode, stabilize


class TrackingTests(unittest.TestCase):
    def setUp(self):
        points = np.full((124, 68, 2), [350, 315], dtype=np.float32)
        points[:, 0] = [270, 300]
        points[:, 16] = [430, 300]
        points[:, 8, 1] = 400
        points[:, 36:42, 0] = 310
        points[:, 42:48, 0] = 390
        points[:, 48:68, 1] = 352
        self.points = points

    def test_nose_crop_and_lower_margin(self):
        boxes = geometry(self.points, 704, 1248)
        self.assertTrue(np.all(boxes == [270, 230, 430, 410]))

    def test_face_scale_jump(self):
        self.points[71, 42:48, 0] = 360
        with self.assertRaises(ValueError):
            geometry(self.points, 704, 1248)

    def test_mouth_outside_box(self):
        self.points[55, 60, 0] = 100
        with self.assertRaises(ValueError):
            geometry(self.points, 704, 1248)

    def test_periodic_smoothing(self):
        self.points[0] += [18, 0]
        boxes = geometry(self.points, 704, 1248)
        self.assertEqual(boxes[1, 0], boxes[-1, 0])
        self.assertGreater(boxes[-1, 0], boxes[62, 0])


class PauseTests(unittest.TestCase):
    def test_edges_and_short_gaps(self):
        pcm = np.repeat(np.array([0]*8 + [1]*2 + [0]*6 + [1]*2 + [0]*8, np.float32), 640)
        w = gate(pcm)
        np.testing.assert_array_equal(w[:5], 0)
        np.testing.assert_array_equal(w[8:-8], 1)
        np.testing.assert_array_equal(w, w[::-1])
        self.assertTrue(np.all(np.diff(w[4:9]) > 0))

    def test_internal_silence(self):
        samples = np.repeat(np.array([1]+[0]*7+[1], np.float32), 640)
        w = gate(samples)
        self.assertEqual(w[4], 0)
        self.assertTrue(np.all(np.diff(w[:5]) < 0))
        np.testing.assert_array_equal(w, w[::-1])


class PackagingTests(unittest.TestCase):
    def test_bounded_colour_correction_and_seam(self):
        frames = np.full((124, 64, 64, 3), [70, 80, 90], np.uint8)
        frames[:5] += 7
        frames[-4:] += 7
        output = stabilize(frames)
        self.assertTrue(np.array_equal(output[0], output[-1]))
        self.assertLess(colour_report(output)["first_step"] + colour_report(output)["max_step"], 7)
        self.assertLessEqual(abs(output.astype(int) - frames.astype(int)).max(), 10)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "video.mp4"
            encode(target, output, 24)
            decoded = decode(target, 64, 64)
            self.assertEqual(output.shape, decoded.shape)
            self.assertTrue(np.array_equal(decoded[0], decoded[-1]))


if __name__ == "__main__":
    unittest.main()
