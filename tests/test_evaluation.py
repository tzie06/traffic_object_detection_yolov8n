"""Run from the repository root with python -m unittest discover -s tests -v."""
import unittest

from src.evaluation import calculate_iou, calculate_metrics, match_predictions


BOX = (0, 0, 100, 100)


def gt(index=1, bbox=BOX):
    return {"id": index, "class_name": "car", "bbox": bbox}


def pred(index=1, score=0.9, bbox=BOX, label="car"):
    return {"id": index, "confidence": score, "bbox": bbox, "class_name": label}


class TestIoU(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(calculate_iou(BOX, BOX), 1)

    def test_partial_and_symmetric(self):
        other = (50, 50, 150, 150)
        self.assertAlmostEqual(calculate_iou(BOX, other), 1 / 7)
        self.assertAlmostEqual(calculate_iou(other, BOX), 1 / 7)

    def test_disjoint_or_touching(self):
        for x in (100, 150):
            with self.subTest(x=x):
                self.assertEqual(calculate_iou(BOX, (x, 0, x + 100, 100)), 0)

    def test_invalid_box(self):
        for bad in [(0, 0, 0, 10), (10, 20, 30, 15)]:
            with self.subTest(box=bad):
                with self.assertRaises(ValueError):
                    calculate_iou(BOX, bad)
                with self.assertRaises(ValueError):
                    calculate_iou(bad, BOX)


class TestMatching(unittest.TestCase):
    def test_exact_threshold(self):
        result = match_predictions([pred(bbox=(0, 0, 50, 100))], [gt()], 0.5)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fn"], 0)

    def test_below_threshold(self):
        result = match_predictions([pred(bbox=(0, 0, 49, 100))], [gt()], 0.5)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))

    def test_wrong_class(self):
        result = match_predictions([pred(label="bus")], [gt()], 0.5)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))

    def test_confidence_priority_and_no_reuse(self):
        # The higher-confidence prediction wins even though its IoU is lower.
        low = pred(1, 0.4)
        high = pred(2, 0.9, (0, 0, 70, 100))
        result = match_predictions([low, high], [gt()], 0.5)
        rows = result["matching_results"]
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))
        self.assertEqual(rows[0]["prediction_id"], 2)
        self.assertEqual(rows[0]["status"], "TP")
        self.assertIsNone(rows[1]["matched_gt_id"])

    def test_best_available_ground_truth(self):
        targets = [gt(1, (0, 0, 70, 100)), gt(2)]
        result = match_predictions([pred(), pred(2, 0.6)], targets, 0.5)
        ids = [row["matched_gt_id"] for row in result["matching_results"]]
        self.assertEqual(ids, [2, 1])

    def test_no_predictions(self):
        result = match_predictions([], [gt()], 0.5)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 0, 1))
        self.assertEqual(result["unmatched_gt"], [gt()])


class TestMetrics(unittest.TestCase):
    def test_three_experiment_rows(self):
        cases = [
            ((16, 8, 7), (16 / 24, 16 / 23, 32 / 47)),
            ((11, 1, 12), (11 / 12, 11 / 23, 22 / 35)),
            ((7, 0, 16), (1, 7 / 23, 14 / 30)),
        ]
        for counts, expected in cases:
            with self.subTest(counts=counts):
                metrics = calculate_metrics(*counts)
                for key, value in zip(("precision", "recall", "f1_score"), expected):
                    self.assertAlmostEqual(metrics[key], value)

    def test_zero_denominators(self):
        for counts in [(0, 0, 0), (0, 0, 5), (0, 5, 0)]:
            with self.subTest(counts=counts):
                metrics = calculate_metrics(*counts)
                for key in ("precision", "recall", "f1_score"):
                    self.assertEqual(metrics[key], 0)

    def test_negative_counts(self):
        for counts in [(-1, 0, 0), (0, -1, 0), (0, 0, -1)]:
            with self.subTest(counts=counts):
                with self.assertRaises(ValueError):
                    calculate_metrics(*counts)


if __name__ == "__main__":
    unittest.main()
