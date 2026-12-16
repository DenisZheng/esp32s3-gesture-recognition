"""Regression tests for the PR #16 review findings.

Covers the P0 authorisation gate, the P1 manifest/path/image-integrity defects
and the P2 per-class report bug.

Stdlib ``unittest`` only: the contract CI job installs no third-party test
runner, and adding one just for these checks would widen the supply-chain
surface of the gate. Synthetic data only; no HaGRID media is read.
"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class DatasetAuthorisationTests(unittest.TestCase):
    def test_missing_license_aborts_before_preflight(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts import p1_v2_local
        from scripts.hagrid_p1 import PreparationError

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            "os.environ", {"CI": "false", "GITHUB_ACTIONS": "false"}
        ), patch.object(p1_v2_local, "check") as check:
            with self.assertRaises(PreparationError):
                p1_v2_local.build(SimpleNamespace(license_ack=Path(tmp) / "missing.json"))
            check.assert_not_called()


class DatasetManifestTests(unittest.TestCase):
    """P1: dataset.yaml must be inside the integrity contract."""

    def test_builder_records_yaml_hash_and_class_order(self):
        src = (ROOT / "scripts/p1_dataset_builder.py").read_text(encoding="utf-8")
        self.assertIn("dataset_yaml_sha256", src)
        self.assertIn("class_names_ordered", src)

    def test_train_entry_verifies_yaml_and_manifest(self):
        src = (ROOT / "scripts/p2_train.py").read_text(encoding="utf-8")
        self.assertIn("recorded_yaml_sha", src)
        self.assertIn("dataset.yaml changed after the dataset was built", src)
        self.assertIn("manifest.aggregate.json", src)
        self.assertIn("require_training_clearance", src)

    def test_probe_experimental_train_strict(self):
        src = (ROOT / "scripts/p2_train.py").read_text(encoding="utf-8")
        self.assertIn("require_training_clearance(dataset, experimental=True)", src)
        self.assertIn("require_training_clearance(dataset, experimental=False)", src)


class RunDirectoryTests(unittest.TestCase):
    """P1: Ultralytics must not fork the run directory behind our back."""

    def test_run_dir_reuse_and_save_dir_verification(self):
        src = (ROOT / "scripts/p2_train.py").read_text(encoding="utf-8")
        self.assertIn("exist_ok=True", src)
        self.assertIn("_verify_save_dir", src)
        self.assertIn("trainer wrote to a different directory than requested", src)


class OptimizerWhitelistTests(unittest.TestCase):
    """P1: the optimiser that froze ESPDet weights must not be selectable."""

    def test_auto_is_not_allowed(self):
        src = (ROOT / "scripts/p2_train.py").read_text(encoding="utf-8")
        self.assertIn('ALLOWED_OPTIMIZERS = ("SGD"', src)
        after = src.split("ALLOWED_OPTIMIZERS")[1].split(")")[0]
        self.assertNotIn('"auto"', after)
        self.assertIn("choices=ALLOWED_OPTIMIZERS", src)


class OnnxExportTests(unittest.TestCase):
    """P1: export and parity must not accept a half-verified graph."""

    def test_export_validates_shapes_and_weights(self):
        src = (ROOT / "scripts/p3_eval.py").read_text(encoding="utf-8")
        self.assertIn("output_shapes", src)
        self.assertIn("_expected_output_shapes(args.imgsz, args.num_classes)", src)
        self.assertIn("staged checkpoint", src)
        self.assertIn('"weights_sha256": source_sha', src)

    def test_parity_requires_every_output(self):
        src = (ROOT / "scripts/p3_eval.py").read_text(encoding="utf-8")
        self.assertIn("missing expected outputs", src)
        self.assertIn("shape_mismatch", src)
        self.assertIn("ONNX exposes", src)


class LocalImageIntegrityTests(unittest.TestCase):
    def test_truncated_jpeg_is_rejected(self):
        from scripts.p1_dataset_sources import LocalImages, SourceError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "one").mkdir()
            images = LocalImages("local-dir", root)
            for raw in (b"", b"\xff\xd8\xff" + b"x" * 100):
                (root / "one/sample.jpg").write_bytes(raw)
                with self.assertRaises(SourceError):
                    images.get("one", "sample")


class V2DecodeTests(unittest.TestCase):
    """P1: the v2 pre-flight claims to decode pixels, so it must.

    Pillow is not installed in the contract CI job (it only needs stdlib), so the
    execute-the-decoder test is skipped there while a static check still guards
    that the decoder is wired into the pre-flight.
    """

    def test_preflight_wires_in_a_real_decoder(self):
        src = (ROOT / "scripts/p1_v2_local.py").read_text(encoding="utf-8")
        self.assertIn("def probe_decoadable", src)
        self.assertIn("image.verify()", src)
        self.assertIn("image.load()", src)
        self.assertIn("decode_probe", src)
        # The short-side expectation must actually be enforced, not just logged.
        self.assertIn("min_side_observed", src)
        self.assertIn("expected >=512", src)

    @unittest.skipUnless(
        importlib.util.find_spec("PIL") is not None,
        "Pillow not installed in this environment (contract CI has no optional deps)",
    )
    def test_real_jpegs_decode_and_corrupt_ones_fail(self):
        from PIL import Image
        from scripts import p1_v2_local

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for i, size in enumerate([(640, 480), (512, 512)]):
                Image.new("RGB", size, (120, 130, 140)).save(folder / f"k{i}.jpg")
            (folder / "bad.jpg").write_bytes(b"\xff\xd8\xff not a jpeg \xff\xd9")

            info = p1_v2_local.probe_decoadable(folder, ["k0", "k1"], limit=4)
            self.assertEqual(info["decoded"], 2)
            self.assertEqual(info["min_side_min"], 480)

            bad = p1_v2_local.probe_decoadable(folder, ["bad"], limit=4)
            self.assertEqual(bad["decoded"], 0)
            self.assertEqual(len(bad["errors"]), 1)


class PerClassReportTests(unittest.TestCase):
    """P2: the report read a key that was never stored, so it was always null."""

    def test_report_reads_stored_key(self):
        src = (ROOT / "scripts/p3_eval.py").read_text(encoding="utf-8")
        self.assertIn('ap95 = per_class.get("ap50_95")', src)
        self.assertNotIn('if "ap" in record.get("per_class", {})', src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
