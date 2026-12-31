"""Run with the worker's MuseTalk dependencies, no checkpoint downloads or generation."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gestures import close_pauses, fit, join
from pauses import gate
from track import geometry
from video import colour_report, decode, encode, stabilize, wall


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

    def test_colours_survive_a_round_trip(self):
        # Mei's wall and Blair's wall. Rounding down used to shift these toward green.
        for colour in ([134, 150, 164], [105, 99, 88]):
            frames = np.full((4, 64, 64, 3), colour, np.uint8)
            with tempfile.TemporaryDirectory() as folder:
                target = Path(folder) / "video.mp4"
                encode(target, frames, 24)
                shift = decode(target, 64, 64).astype(int) - frames
            self.assertLessEqual(np.abs(shift.mean((0, 1, 2))).max(), 1)


class GestureTests(unittest.TestCase):
    def setUp(self):
        # A bright hand crosses the lower half and is home again before the last frames.
        self.frames = np.full((158, 96, 64, 3), 90, np.uint8)
        for i in range(30, 120):
            self.frames[i, 50:90, 10:50] = 200

    def test_hands_do_not_shift_the_colours(self):
        output = stabilize(self.frames, reference=wall)
        np.testing.assert_array_equal(output, self.frames)

    def test_clips_share_their_first_picture(self):
        first = np.full((96, 64, 3), 93, np.uint8)
        output = stabilize(self.frames, first, wall)
        np.testing.assert_array_equal(output[0], first)
        np.testing.assert_array_equal(output[-1], first)
        np.testing.assert_array_equal(output[60], self.frames[60])

    def test_join_shows_the_shared_picture_once(self):
        clips = [np.array([0, 1, 2, 0]), np.array([0, 5, 6, 0]), np.array([0, 8, 0])]
        self.assertEqual(join(clips).tolist(), [0, 1, 2, 0, 5, 6, 0, 8, 0])
        self.assertEqual(join([c.tolist() for c in clips]), join(clips).tolist())

    def test_sound_ends_with_the_last_picture(self):
        pcm = np.zeros(10 * 640, np.float32)
        pcm[:3 * 640] = .3
        self.assertEqual(len(fit(pcm, 8)), 8 * 640)
        self.assertEqual(len(fit(pcm, 12)), 10 * 640)
        with self.assertRaises(ValueError):
            fit(pcm, 2)

    def test_silence_uses_the_closed_mouth(self):
        images = np.zeros((3, 4, 4, 3), np.uint8)
        spoken = [np.full((4, 4, 3), 100, np.uint8) for _ in range(3)]
        result = close_pauses(spoken, images, [0, 1, 2], np.array([0, .5, 1]))
        self.assertEqual([int(f.max()) for f in result], [0, 50, 100])


if __name__ == "__main__":
    unittest.main()
