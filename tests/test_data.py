import unittest
from pathlib import Path

from src.data import load_jsonl


class DataTest(unittest.TestCase):
    def test_train_and_test_load(self):
        root = Path(__file__).parents[1]
        train = load_jsonl(str(root / "data/train.jsonl"))
        test = load_jsonl(str(root / "data/test.jsonl"))
        self.assertGreaterEqual(len(train), 10)
        self.assertGreaterEqual(len(test), 10)
        self.assertTrue(all("actions" in row for row in train + test))


if __name__ == "__main__":
    unittest.main()
