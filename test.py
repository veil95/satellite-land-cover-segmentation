import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from data import training_pairs
from dataset import read_mask


class DatasetTests(unittest.TestCase):
    def test_resizing_masks_preserves_labels_and_maps_unknown_colors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            mask = np.array([[[10, 20, 30], [1, 2, 3]]], dtype=np.uint8)
            Image.fromarray(mask).save(path)
            palette = {"water": (10, 20, 30), "unknown": (0, 0, 0)}

            labels = read_mask(path, (4, 2), palette)

            np.testing.assert_array_equal(labels, [[0, 0, 1, 1], [0, 0, 1, 1]])

    def test_validation_uses_labeled_train_images_when_valid_is_unlabeled(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory)
            train = dataset / "train"
            valid = dataset / "valid"
            train.mkdir()
            valid.mkdir()
            (valid / "100_sat.jpg").touch()
            for index in range(5):
                (train / f"{index}_sat.jpg").touch()
                (train / f"{index}_mask.png").touch()

            training, validation = training_pairs(dataset, seed=42, limit=None)

            self.assertEqual((len(training), len(validation)), (4, 1))
            self.assertTrue(set(training).isdisjoint(validation))
            self.assertEqual(training_pairs(dataset, 42, None), (training, validation))

    def test_validation_uses_complete_pairs_in_partially_labeled_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory)
            train = dataset / "train"
            valid = dataset / "valid"
            train.mkdir()
            valid.mkdir()
            train_pair = (train / "1_sat.jpg", train / "1_mask.png")
            valid_pair = (valid / "2_sat.jpg", valid / "2_mask.png")
            for path in (*train_pair, *valid_pair, valid / "3_sat.jpg"):
                path.touch()

            self.assertEqual(training_pairs(dataset, 42, None), ([train_pair], [valid_pair]))


if __name__ == "__main__":
    unittest.main()
