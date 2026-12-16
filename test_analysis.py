"""Check both the numerical method and the published results without downloads."""

import json, unittest
from pathlib import Path
import numpy as np
import analyse as a

OUT = Path(__file__).parent / "results"


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.runs = json.loads((OUT / "evidence.json").read_text())

    def test_report(self):
        rows = json.loads((OUT / "summary.json").read_text())
        self.assertGreater(len(rows), 1)
        for i, (row, run) in enumerate(zip(rows, self.runs, strict=True)):
            self.assertEqual(list(row.values()), [run["label"], *run["metrics"]])
            self.assertTrue(np.isfinite(run["metrics"]).all())
            self.assertTrue(run["examples"])
            self.assertTrue((OUT / f"view-{i}.png").read_bytes().startswith(b"\x89PNG"))

    def test_method(self):
        for run in self.runs:
            matrix = np.array(run["matrix"])
            np.testing.assert_allclose(matrix, matrix.T)
            np.testing.assert_allclose(matrix.diagonal(), 1)
            self.assertAlmostEqual(run["history"][-1], run["metrics"][0], places=3)


if __name__ == "__main__":
    unittest.main()
