import tempfile
import unittest
from pathlib import Path

from src.preprocess import ROOT, prepare, read_splits


class TestCSV(unittest.TestCase):
    def test_frozen_split(self):
        parts = read_splits()
        self.assertEqual(list(map(len, parts)), [7000, 1500, 1500])
        batches = prepare(parts, 5)
        self.assertEqual([len(b["y"]) for b in batches], [6797, 1436, 1436])
        self.assertEqual(batches[0]["x"].shape[1], 132)
        self.assertEqual(batches[0]["seq"].shape[1], 11)

    def test_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for split in ("train", "valid"):
                (folder / f"{split}.csv").write_bytes(
                    (ROOT / "data/train.csv").read_bytes()
                )
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                read_splits(folder)
