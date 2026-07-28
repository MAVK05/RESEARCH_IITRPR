import csv
import os
import tempfile
import unittest

from adaptive_grid_gaussian_emotion import evaluate_predictions, estimate_emotion_state_with_confidence


class ResearchMetricsTests(unittest.TestCase):
    def test_evaluate_predictions_reports_accuracy_and_class_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            predictions_path = os.path.join(tmpdir, "predictions.csv")
            ground_truth_path = os.path.join(tmpdir, "ground_truth.csv")

            with open(predictions_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["frame", "emotion_label", "intensity", "confidence"])
                writer.writerow([1, "happy", 1.0, 0.8])
                writer.writerow([2, "neutral", 0.3, 0.7])

            with open(ground_truth_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["frame", "emotion_label"])
                writer.writerow([1, "happy"])
                writer.writerow([2, "sad"])

            metrics = evaluate_predictions(predictions_path, ground_truth_path)

            self.assertEqual(metrics["accuracy"], 0.5)
            self.assertEqual(metrics["class_metrics"]["happy"]["precision"], 1.0)
            self.assertEqual(metrics["class_metrics"]["happy"]["recall"], 1.0)
            self.assertEqual(metrics["n_evaluated"], 2)

    def test_confidence_is_bounded_between_zero_and_one(self):
        _, _, confidence = estimate_emotion_state_with_confidence(None, None, frame_change=0.0, thermal=False)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)


if __name__ == "__main__":
    unittest.main()
