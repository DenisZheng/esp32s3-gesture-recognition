import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.data_contract import CLASS_NAMES, YAML_NAMES
from scripts.p3_eval import (
    EvalError,
    _check_dataset,
    _compare_decoded,
    _compare_nms_detections,
    _expected_output_shapes,
    _source_label_record,
    _tensor_error,
    _validate_model_classes,
    build_parser,
)


class P3ClassCountTests(unittest.TestCase):
    def test_old_output_channels_are_rejected(self):
        with self.assertRaises(EvalError):
            _expected_output_shapes(224, 10)

    def test_224_shape_contract_uses_34_class_score_channels(self):
        shapes = dict(_expected_output_shapes(224, 34))
        self.assertEqual(shapes["score0"], (1, 34, 28, 28))
        self.assertEqual(shapes["score1"], (1, 34, 14, 14))
        self.assertEqual(shapes["score2"], (1, 34, 7, 7))
        self.assertEqual(len(CLASS_NAMES), 34)

    def test_expected_shapes_reject_unsupported_count_and_input_size(self):
        with self.assertRaises(EvalError):
            _expected_output_shapes(224, 11)
        with self.assertRaises(EvalError):
            _expected_output_shapes(225, 34)

    def test_checkpoint_must_match_class_count_and_official_order(self):
        names = CLASS_NAMES
        model = SimpleNamespace(
            model=SimpleNamespace(yaml={"nc": 34}),
            names=dict(enumerate(names)),
        )
        self.assertEqual(_validate_model_classes(model, 34), names)
        with self.assertRaises(EvalError):
            _validate_model_classes(model, 10)
        old_model = SimpleNamespace(model=SimpleNamespace(yaml={"nc": 10}))
        with self.assertRaises(EvalError):
            _validate_model_classes(old_model, 34)

        reordered = SimpleNamespace(
            model=SimpleNamespace(yaml={"nc": 34}),
            names={**dict(enumerate(names)), 0: names[1], 1: names[0]},
        )
        with self.assertRaises(EvalError):
            _validate_model_classes(reordered, 34)

    def test_dataset_yaml_class_count_must_match_requested_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.yaml"
            path.write_text("nc: 34\n" + YAML_NAMES, encoding="utf-8")
            self.assertEqual(_check_dataset(path, 34)["dataset_yaml"], str(path))
            with self.assertRaises(EvalError):
                _check_dataset(path, 10)
            for text in ("nc: 10\n" + YAML_NAMES, "nc: 34\n" + YAML_NAMES.replace("0: grabbing", "0: grip")):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(EvalError):
                    _check_dataset(path, 34)

    def test_cli_defaults_to_34_and_accepts_explicit_image_parity(self):
        parser = build_parser()
        export = parser.parse_args(["export", "--weights", "w.pt", "--run-dir", "out"])
        self.assertEqual(export.num_classes, 34)
        parity = parser.parse_args([
            "parity", "--onnx", "m.onnx", "--weights", "w.pt",
            "--run-dir", "out", "--num-classes", "34", "--image", "frame.jpg",
            "--image", "other.jpg",
        ])
        self.assertEqual(parity.num_classes, 34)
        self.assertEqual(parity.image, [Path("frame.jpg"), Path("other.jpg")])
        self.assertEqual(parity.max_det, 300)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is available in the P3 runtime")
class P3DetectionParityTests(unittest.TestCase):
    def test_nms_match_ignores_order_but_preserves_class_and_geometry(self):
        reference = [
            [1.0, 2.0, 20.0, 24.0, 0.91, 3.0],
            [30.0, 40.0, 60.0, 70.0, 0.82, 7.0],
        ]
        candidate = [
            [30.0001, 40.0001, 60.0001, 70.0001, 0.82001, 7.0],
            [1.0001, 2.0001, 20.0001, 24.0001, 0.91001, 3.0],
        ]
        result = _compare_nms_detections(reference, candidate)
        self.assertTrue(result["passed"])
        self.assertEqual(result["matched_detections"], 2)

    def test_nms_rejects_class_or_count_mismatch(self):
        detection = [[1.0, 2.0, 20.0, 24.0, 0.91, 3.0]]
        wrong_class = [[1.0, 2.0, 20.0, 24.0, 0.91, 4.0]]
        self.assertFalse(_compare_nms_detections(detection, wrong_class)["passed"])
        self.assertFalse(_compare_nms_detections(detection, [])["passed"])

    def test_nms_accepts_both_empty_detection_sets(self):
        self.assertTrue(_compare_nms_detections([], [])["passed"])

    def test_decoded_tensor_comparison_rejects_nonfinite_and_wrong_shapes(self):
        with self.assertRaisesRegex(EvalError, "shape_mismatch"):
            _tensor_error("decoded", [[1.0, 2.0]], [[1.0], [2.0]])
        with self.assertRaisesRegex(EvalError, "non-finite"):
            _tensor_error("decoded", [float("inf")], [float("inf")])
        self.assertFalse(_tensor_error("decoded", [0.0], [0.01])["passed"])

    def test_decoded_gate_uses_pixels_and_probabilities_separately(self):
        import numpy as np

        reference = np.full((1, 38, 1), 0.5)
        reference[0, 0, 0] = 0.04
        candidate = reference.copy()
        candidate[0, 0, 0] += 0.00164
        self.assertTrue(_compare_decoded(reference, candidate, 34)["passed"])

        candidate[0, 0, 0] += 0.01
        self.assertFalse(_compare_decoded(reference, candidate, 34)["boxes"]["passed"])
        candidate = reference.copy()
        candidate[0, 4, 0] += 0.0001
        self.assertFalse(_compare_decoded(reference, candidate, 34)["scores"]["passed"])


class P3CoverageTests(unittest.TestCase):
    def test_yolo_dataset_image_records_label_coverage_without_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "images" / "val" / "gesture" / "frame.jpg"
            label = root / "labels" / "val" / "gesture" / "frame.txt"
            image.parent.mkdir(parents=True)
            label.parent.mkdir(parents=True)
            image.write_bytes(b"test-image")
            label.write_text("3 0.5 0.5 0.2 0.2\n7 0.3 0.4 0.1 0.2\n", encoding="utf-8")
            result = _source_label_record(image, 34)
            self.assertEqual(result["split"], "val")
            self.assertEqual(result["label_class_ids"], [3, 7])
            self.assertEqual(result["label_instances"], 2)
            self.assertNotIn("path", result)

            label.write_text("", encoding="utf-8")
            empty = _source_label_record(image, 34)
            self.assertEqual(empty["label_class_ids"], [])
            self.assertTrue(empty["empty_label"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
