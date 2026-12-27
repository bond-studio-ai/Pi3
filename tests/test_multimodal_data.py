import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from pi3.utils.basic import load_images_as_tensor, load_multimodal_data


class MultimodalDataTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def frame(self, index, size=(14, 14)):
        Image.new("RGB", size, (index, 0, 0)).save(self.path / f"{index}.png")

    def load(self, conditions=None, interval=1):
        return load_multimodal_data(
            str(self.path), conditions, interval=interval, PIXEL_LIMIT=196, verbose=False
        )

    def test_missing_frames_are_an_input_error_only_for_multimodal_loader(self):
        for state in ("empty", "unreadable"):
            with self.subTest(state=state):
                with self.assertRaisesRegex(ValueError, "No usable frames"):
                    self.load()
                self.assertEqual(load_images_as_tensor(str(self.path), verbose=False).numel(), 0)
            (self.path / "0.png").write_bytes(b"corrupt")

    def test_condition_rows_follow_source_indices_and_frame_sizes(self):
        for index in range(5):
            self.frame(index, size=(28, 14) if index == 4 else (14, 14))
        (self.path / "2.png").write_bytes(b"corrupt")
        poses = np.repeat(np.eye(4, dtype=np.float32)[None], 5, axis=0)
        poses[:, 0, 3] = np.arange(5)
        depths = np.arange(1, 6, dtype=np.float32).reshape(5, 1, 1)
        intrinsics = np.repeat(np.eye(3, dtype=np.float32)[None], 5, axis=0)
        intrinsics[:, 0, 0] = np.arange(1, 6)
        intrinsics[:, 1, 2] = np.arange(5)
        original = intrinsics.copy()
        images, aligned = self.load(dict(poses=poses, depths=depths, intrinsics=intrinsics), 2)
        self.assertEqual(images.shape, (1, 2, 3, 14, 14))
        self.assertEqual((images[0, :, 0, 0, 0] * 255).round().tolist(), [0, 4])
        self.assertEqual(aligned["poses"][0, :, 0, 3].tolist(), [0, 4])
        self.assertEqual(aligned["depths"][0, :, 0, 0].tolist(), [1, 5])
        self.assertEqual(aligned["intrinsics"][0, :, 0, 0].tolist(), [1, 2.5])
        self.assertEqual(aligned["intrinsics"][0, :, 1, 2].tolist(), [0, 4])
        np.testing.assert_array_equal(intrinsics, original)

    def test_resize_failure_discards_only_the_matching_condition_row(self):
        for index in range(3):
            self.frame(index)
        resize = Image.Image.resize

        def fail_middle(image, *args, **kwargs):
            if image.getpixel((0, 0))[0] == 1:
                raise OSError("invalid data")
            return resize(image, *args, **kwargs)

        with patch.object(Image.Image, "resize", fail_middle):
            _, conditions = self.load({"depths": np.array([[[1]], [[2]], [[3]]], dtype=np.float32)})
            self.assertEqual(conditions["depths"][0, :, 0, 0].tolist(), [1, 3])
        with patch.object(Image.Image, "resize", side_effect=OSError("invalid data")):
            with self.assertRaisesRegex(ValueError, "No usable frames"):
                self.load()

    def test_condition_lengths_match_unsampled_input_even_if_last_row_is_skipped(self):
        self.frame(0)
        self.frame(1)
        for key, shape in (("poses", (4, 4)), ("depths", (14, 14)), ("intrinsics", (3, 3))):
            for count in (1, 3):
                with self.subTest(key=key, count=count):
                    with self.assertRaisesRegex(ValueError, key):
                        self.load({key: np.zeros((count, *shape), dtype=np.float32)}, interval=2)

    def test_video_uses_original_frame_numbers_and_releases_capture(self):
        frames = [np.zeros((14, 14, 3), dtype=np.uint8) for _ in range(3)]
        depths = np.array([[[np.nan]], [[2]], [[3]]], dtype=np.float32)
        with patch("pi3.utils.basic.cv2.VideoCapture") as capture:
            video = capture.return_value
            video.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
            images, conditions = load_multimodal_data(
                "input.mp4", {"depths": depths}, interval=2, PIXEL_LIMIT=196, verbose=False
            )
        video.release.assert_called_once()
        self.assertEqual(images.shape, (1, 2, 3, 14, 14))
        self.assertEqual(conditions["depths"][0, :, 0, 0].tolist(), [0, 3])
        self.assertIsNone(conditions["poses"])
        self.assertIsNone(conditions["intrinsics"])

    def test_rejects_zero_interval_before_decoding(self):
        with self.assertRaisesRegex(ValueError, "interval"):
            self.load(interval=0)

    def test_unconditioned_result_matches_image_loader(self):
        self.frame(1)
        images, conditions = self.load()
        torch.testing.assert_close(images[0], load_images_as_tensor(str(self.path), PIXEL_LIMIT=196, verbose=False))
        self.assertEqual(conditions, {"poses": None, "depths": None, "intrinsics": None})
