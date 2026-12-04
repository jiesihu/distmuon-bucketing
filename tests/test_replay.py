import unittest
from pathlib import Path
from examples.replay import replay


class CapturedReplayTests(unittest.TestCase):
    def test_captured_candidates(self):
        fixtures = sorted((Path(__file__).resolve().parents[1] / "results" / "fixtures").glob("*.json"))
        self.assertEqual(len(fixtures), 2)
        for path in fixtures:
            with self.subTest(case=path.stem):
                replay(path)
