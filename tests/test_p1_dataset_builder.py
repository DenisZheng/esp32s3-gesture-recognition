"""仅用合成数据检查 34 类构建、完整性和通用 ZIP/Range 读取。

Every person ID, image and signoff below is fictional. No HaGRID datasets,
actual downloads, trained checkpoints or external services in CI.
"""
from __future__ import annotations

import json
import os
import tempfile
import urllib.error
import unittest
import zipfile
import zlib
from pathlib import Path
from unittest.mock import patch

from scripts.data_contract import CLASS_NAMES, HAGRID_COMPOUND_GESTURES, SOURCE_TO_INDEX
from scripts.hagrid_p1 import OFFICIAL_LICENSE_SHA256
from scripts.hagrid_image_zip64 import ImageMember
from scripts.p1_dataset_builder import (
    DatasetBuildError, build_dataset, offline_plan, verify_output,
)
from scripts.p1_dataset_sources import (
    ByteBudget, LocalImages, MeteredHTTPRange, RemoteImages, SourceError, _atomic_private_write,
)

SOURCES = tuple(SOURCE_TO_INDEX)
COUNTS = {"train": 2, "val": 1, "test": 1}


def fictional_jpeg(key):
    return b"\xff\xd8\xff" + key.encode("ascii") * 2 + b"\xff\xd9"


@patch.dict(os.environ, {"CI": "false", "GITHUB_ACTIONS": "false"})
class HaGRID34DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ann = self.root / "annotations"
        self.photos = self.root / "images"
        self.zips = self.root / "zips"
        self.output = self.root / "processed"
        self.license = self.root / "license.private.json"
        self.license.write_text(json.dumps({
            "reviewer": "SYNTHETIC TEST ONLY",
            "reviewed_on": "2026-10-20",
            "license_pdf_sha256": OFFICIAL_LICENSE_SHA256,
            "permitted_scope": "research_only",
            "accept_terms": True,
        }))
        self.synthetic = {}
        for split in ("train", "val", "test"):
            for source in SOURCES:
                rows = {}
                for i in range(3):
                    stem = f"SYNTHETIC_{split}_{source}_{i}"
                    rows[stem] = {
                        "user_id": f"FICTIONAL_ID_{split}_{source}_{i}",
                        "bboxes": [[0.1, 0.15, 0.3, 0.4]],
                        "labels": [source],
                        "united_bbox": None, "united_label": None,
                        "meta": {"private": "FAKE_NEVER_EXPOSE"},
                    }
                    if source in HAGRID_COMPOUND_GESTURES:
                        rows[stem]["united_label"] = [source]
                        rows[stem]["united_bbox"] = [[0.1, 0.15, 0.7, 0.4]]
                    picture = self.photos / source / (stem + ".jpg")
                    picture.parent.mkdir(parents=True, exist_ok=True)
                    picture.write_bytes(fictional_jpeg(stem))
                path = self.ann / split / (source + ".json")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(rows))
                self.synthetic[(split, source)] = rows

    def make_archives(self, *, malicious=None):
        self.zips.mkdir(exist_ok=True)
        for source in SOURCES:
            with zipfile.ZipFile(
                self.zips / (source + ".zip"), "w",
                compression=zipfile.ZIP_DEFLATED, allowZip64=True
            ) as z:
                for file in (self.photos / source).glob("*.jpg"):
                    entry = file.name if source == "no_gesture" else f"{source}/{file.name}"
                    z.write(file, entry)
                if source == "no_gesture":
                    z.writestr("__MACOSX/._ignored.jpg", b"not a source JPEG")
                if malicious and source == "one":
                    z.writestr(malicious, b"\xff\xd8\xffnotme\xff\xd9")

    def build(self, **extra):
        return build_dataset(
            "local-dir", self.output, self.license,
            annotations=self.ann, images=self.photos, counts=COUNTS, **extra,
        )

    def build_full(self, **extra):
        return build_dataset(
            "local-dir", self.output, self.license,
            annotations=self.ann, images=self.photos, counts=None, full=True,
            **extra,
        )

    def test_full_mode_takes_every_valid_sample(self):
        """--full must not be capped at the 2000/source per-split limit."""
        result = self.build_full()
        # Fixture has 3 candidate images per source/split.
        self.assertEqual(result["by_split"], {"train": 102, "val": 102, "test": 102})
        manifest = json.loads((self.output / "manifest.aggregate.json").read_text())
        self.assertEqual(manifest["selection_mode"], "full_available_valid_records")

    def test_full_mode_rejects_quota_or_non_local(self):
        with self.assertRaises(DatasetBuildError):
            build_dataset(
                "local-dir", self.output, self.license,
                annotations=self.ann, images=self.photos,
                counts=COUNTS, full=True,
            )
        with self.assertRaises(DatasetBuildError):
            build_dataset(
                "local-zip", self.output, self.license, full=True,
            )

    def test_full_mode_drops_cross_split_duplicate_without_failing(self):
        """Cross-split duplicate bytes are dropped without aborting the build."""
        source = SOURCES[0]
        original = self.photos / source / f"SYNTHETIC_train_{source}_0.jpg"
        duplicate = self.photos / source / "SYNTHETIC_duplicate.jpg"
        duplicate.write_bytes(original.read_bytes())
        doc_path = self.ann / "val" / f"{source}.json"
        doc = json.loads(doc_path.read_text())
        doc["SYNTHETIC_duplicate"] = {
            "user_id": "FICTIONAL_ID_duplicate",
            "bboxes": [[0.1, 0.15, 0.3, 0.4]],
            "labels": [source],
            "united_bbox": None,
            "united_label": None,
        }
        doc_path.write_text(json.dumps(doc))
        result = self.build_full()
        self.assertEqual(result["status"], "HAGRID34_CANDIDATE_BUILT_PENDING_HUMAN_QA")
        manifest = json.loads((self.output / "manifest.aggregate.json").read_text())
        self.assertEqual(manifest["dropped_cross_split_duplicate_bytes"], 1)

    def test_offline_plan_keeps_exact_class_contract(self):
        report = offline_plan(COUNTS)
        self.assertEqual(report["requested_images_total"], 136)
        self.assertEqual(report["class_names"], list(CLASS_NAMES))
        self.assertEqual(report["sources"], list(SOURCES))
        self.assertEqual(report["no_gesture_class_id"], 33)
        self.assertFalse(report["actual_download_or_training_started"])

    def test_manual_directory_can_link_images_without_copying(self):
        if os.name == "nt":
            self.skipTest("Windows symlink privilege is not guaranteed in CI")
        result = self.build(link_images=True)
        self.assertEqual(result["image_storage"], "symlink")
        image = next((self.output / "images").rglob("*.jpg"))
        self.assertTrue(image.is_symlink())
        self.assertEqual(image.resolve(), (self.photos / image.parts[-2] / image.name).resolve())
        self.assertEqual(verify_output(self.output)["samples"], 136)

    def test_manual_directory_builds_three_splits_all_34_classes(self):
        result = self.build()
        self.assertEqual(result["status"], "HAGRID34_CANDIDATE_BUILT_PENDING_HUMAN_QA")
        self.assertEqual(result["by_split"], {"train": 68, "val": 34, "test": 34})
        self.assertFalse(result["human_qa_and_legal_pass"])
        self.assertTrue((self.output / "dataset.yaml").is_file())
        self.assertEqual(verify_output(self.output)["samples"], 136)
        m = json.loads((self.output / "manifest.aggregate.json").read_text())
        self.assertEqual(m["no_hand_negative_images_auto_created"], 0)
        self.assertEqual(set(m["box_counts"]), set(CLASS_NAMES))
        self.assertTrue(all(count == 4 for count in m["box_counts"].values()))
        self.assertEqual(m["model_classes"], 34)
        self.assertEqual(m["class_names_ordered"], list(CLASS_NAMES))
        self.assertNotIn("FICTIONAL_ID_", json.dumps(m))
        self.assertNotIn("FAKE_NEVER_EXPOSE", json.dumps(m))
        gesture = next((self.output / "labels/train/no_gesture").glob("*.txt"))
        self.assertTrue(gesture.read_text().startswith("33 "))
        for name in HAGRID_COMPOUND_GESTURES:
            row = next((self.output / "labels/train" / name).glob("*.txt")).read_text()
            self.assertEqual(int(row.split()[0]), SOURCE_TO_INDEX[name])
            self.assertAlmostEqual(float(row.split()[3]), 0.7)

    def test_training_uses_the_verified_dataset_and_requires_signoff(self):
        from scripts.p2_train import TrainError, check_dataset, require_training_clearance
        self.build()
        path = self.output / "dataset.yaml"
        dataset = check_dataset(path)
        self.assertEqual(dataset["images_per_split"]["train"], 68)
        with self.assertRaises(TrainError):
            require_training_clearance(dataset, experimental=False)
        with self.assertRaises(TrainError):
            check_dataset(path, 10)
        path.write_text(path.read_text().replace("nc: 34", "nc: 10"))
        with self.assertRaises(TrainError):
            check_dataset(path)

    def test_reject_legacy_before_output(self):
        with self.assertRaisesRegex(DatasetBuildError, "34 classes"):
            self.build(num_classes=10)
        self.assertFalse(self.output.exists())

    def test_missing_license_refuses_before_file_scan(self):
        self.license.unlink()
        with self.assertRaisesRegex(DatasetBuildError, "approval"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_public_ci_cannot_process_actual_local_or_remote_media(self):
        with patch.dict(os.environ, {"CI": "true", "GITHUB_ACTIONS": "true"}):
            with self.assertRaisesRegex(DatasetBuildError, "forbidden in CI"):
                self.build()
        self.assertFalse(self.output.exists())

    def test_unknown_second_hand_rejects_entire_frame(self):
        path = self.ann / "train/one.json"
        doc = json.loads(path.read_text())
        poisoned = next(iter(doc))
        doc[poisoned]["labels"] = ["one", "unknown"]
        doc[poisoned]["bboxes"].append([0.6, 0.1, 0.2, 0.3])
        path.write_text(json.dumps(doc))
        result = self.build()
        self.assertEqual(result["by_split"]["train"], 68)
        # Fails closed by skipping contaminated candidate, never dropping its
        # unapproved second hand from output labels.
        self.assertFalse((self.output / f"images/train/one/{poisoned}.jpg").exists())

    def test_duplicate_subject_across_train_test_keeps_train_only(self):
        path = self.ann / "test/one.json"
        doc = json.loads(path.read_text())
        key = next(iter(doc))
        doc[key]["user_id"] = next(
            iter(self.synthetic[("train", "one")].values())
        )["user_id"]
        path.write_text(json.dumps(doc))
        self.build_full()
        m = json.loads((self.output / "manifest.aggregate.json").read_text())
        self.assertEqual(m["dropped_cross_split_subject_records"], {"train": 0, "val": 0, "test": 1})
        self.assertEqual(m["by_split"], {"train": 102, "val": 102, "test": 101})
        self.assertFalse((self.output / "images/test/one" / (key + ".jpg")).exists())

    def test_too_few_licensed_jpgs_rolls_back_complete_output(self):
        for path in list((self.photos / "one").glob("SYNTHETIC_train_one_*.jpg"))[:2]:
            path.unlink()
        with self.assertRaisesRegex(DatasetBuildError, "Insufficient"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_corrupted_label_fails_integrity_recheck(self):
        self.build()
        label = next((self.output / "labels/train/one").glob("*.txt"))
        label.write_text("9 0.5 0.5 0.2 0.2\n")
        with self.assertRaisesRegex(DatasetBuildError, "label changed"):
            verify_output(self.output)

    def test_dataset_output_is_never_overwritten(self):
        self.build()
        with self.assertRaisesRegex(DatasetBuildError, "already exists"):
            self.build()

    def test_quota_guards_reject_more_than_2000_or_boolean(self):
        for value in (0, 2001, True):
            with self.assertRaises(DatasetBuildError):
                offline_plan(dict(COUNTS, train=value))

    def test_zip_reader_keeps_member_names_private_and_safe(self):
        self.make_archives()
        images = LocalImages("local-zip", self.zips)
        self.addCleanup(images.close)
        for source in ("no_gesture", "hand_heart2"):
            stem = f"SYNTHETIC_train_{source}_0"
            self.assertEqual(images.get(source, stem), fictional_jpeg(stem))

    def test_zip_path_traversal_is_not_extracted(self):
        self.make_archives(malicious="../escaped.jpg")
        images = LocalImages("local-zip", self.zips)
        self.addCleanup(images.close)
        with self.assertRaises(SourceError):
            images.has("one", "sample")
        self.assertFalse((self.root / "escaped.jpg").exists())


class OfflineRemoteResumeTests(unittest.TestCase):
    def test_private_resumable_member_hits_crc_checked_cache(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            data = fictional_jpeg("one_sample")
            m = ImageMember(
                "one/SYNTHETIC.jpg", offset=0, compressed=10,
                uncompressed=len(data), crc32=zlib.crc32(data),
                method=8, flags=0,
            )
            reader = RemoteImages(cache, ByteBudget(1024 * 1024))
            reader.index["one"] = {"SYNTHETIC": m}
            reader.transport["one"] = object()
            with patch("scripts.p1_dataset_sources.imagezip.read_jpeg", return_value=data) as fetch:
                self.assertEqual(reader.get("one", "SYNTHETIC"), data)
                self.assertEqual(reader.get("one", "SYNTHETIC"), data)
                fetch.assert_called_once()
            p = cache / "images/one/SYNTHETIC.jpg"
            self.assertTrue(p.is_file())
            p.write_bytes(b"tampered")
            with self.assertRaisesRegex(SourceError, "CRC invalid"):
                reader.get("one", "SYNTHETIC")

    def test_remote_503_range_retry_is_bounded_and_charged(self):
        from scripts.hagrid_image_zip64 import ImageRangeError, HTTPRange
        net = MeteredHTTPRange.__new__(MeteredHTTPRange)
        net.budget = ByteBudget(20)
        http = urllib.error.HTTPError(
            "https://example.invalid/test", 503, "temporarily unavailable", {}, None
        )
        def retry_then_succeed(*_args):
            if attempts[0] == 0:
                attempts[0] += 1
                try:
                    raise http
                except urllib.error.HTTPError as underlying:
                    raise ImageRangeError("Image archive HTTP byte-range read failed") from underlying
            return b"ABCD"
        attempts = [0]
        with patch.object(HTTPRange, "get", side_effect=retry_then_succeed):
            with patch("scripts.p1_dataset_sources.time.sleep") as sleep:
                self.assertEqual(net.get(10, 13), b"ABCD")
                sleep.assert_called_once()
        self.assertEqual(net.budget.used, 8)

    def test_remote_non_transient_403_has_no_retry(self):
        from scripts.hagrid_image_zip64 import ImageRangeError, HTTPRange
        net = MeteredHTTPRange.__new__(MeteredHTTPRange)
        net.budget = ByteBudget(20)
        http = urllib.error.HTTPError(
            "https://example.invalid/test", 403, "not authorized", {}, None
        )
        def deny(*_args):
            try:
                raise http
            except urllib.error.HTTPError as underlying:
                raise ImageRangeError("Image archive HTTP byte-range read failed") from underlying
        with patch.object(HTTPRange, "get", side_effect=deny) as attempted:
            with patch("scripts.p1_dataset_sources.time.sleep") as sleep:
                with self.assertRaises(ImageRangeError):
                    net.get(10, 13)
                attempted.assert_called_once()
                sleep.assert_not_called()
        self.assertEqual(net.budget.used, 4)

    def test_atomic_cache_write_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cache/one/photo.jpg"
            _atomic_private_write(p, fictional_jpeg("one"))
            with self.assertRaisesRegex(SourceError, "overwrite"):
                _atomic_private_write(p, fictional_jpeg("two"))
            self.assertTrue(p.is_file())


if __name__ == "__main__":
    unittest.main()
