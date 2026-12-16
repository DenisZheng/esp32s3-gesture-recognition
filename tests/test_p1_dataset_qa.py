"""Tests for scripts/p1_dataset_qa.py — the human QA sign-off path.

Synthetic datasets only. The point of these tests is that the *guard rails* work:
a blank form, a rubber-stamped form, a swapped image or a stale manifest must all
fail closed.
"""
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import p1_dataset_qa as qa, p1_qa_server as server  # noqa: E402

CLASSES = qa.CLASS_NAMES


def _jpeg(tag: str) -> bytes:
    return b"\xff\xd8\xff" + tag.encode() * 4 + b"\xff\xd9"


def make_dataset(root: Path, per_class: int = 6) -> Path:
    """Smallest dataset that satisfies the QA tool's expectations."""
    dataset = root / "data" / "processed" / "ds"
    for name in CLASSES:
        for kind in ("images", "labels"):
            (dataset / kind / "train" / name).mkdir(parents=True, exist_ok=True)

    rows = []
    counts = {"train": 0, "val": 0, "test": 0}
    for index, name in enumerate(CLASSES):
        for i in range(per_class):
            split = "train"
            filename = f"{name}_{i}.jpg"
            img = dataset / "images" / split / name / filename
            img.write_bytes(_jpeg(f"{name}{i}"))
            label = dataset / "labels" / split / name / (filename[:-4] + ".txt")
            label.write_text(f"{index} 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            counts[split] += 1
            rows.append({
                "image": f"images/{split}/{name}/{filename}",
                "sha256": hashlib.sha256(img.read_bytes()).hexdigest(),
                "label": f"labels/{split}/{name}/{filename[:-4]}.txt",
                "label_sha256": hashlib.sha256(label.read_bytes()).hexdigest(),
            })

    aggregate = {
        "schema_version": 1,
        "status": "HAGRID34_CANDIDATE_BUILT_PENDING_HUMAN_QA",
        "model_classes": 34,
        "class_names_ordered": list(CLASSES),
        "by_split": counts,
        "human_visual_decode_and_legal_qa_status": "PENDING",
        "P1_pass": False,
    }
    aggregate_bytes = json.dumps(aggregate, indent=2, sort_keys=True).encode()
    (dataset / "manifest.aggregate.json").write_bytes(aggregate_bytes)
    private = {
        "schema_version": 1,
        "sample_files": rows,
        "aggregate_sha256": hashlib.sha256(
            json.dumps(aggregate, sort_keys=True).encode()
        ).hexdigest(),
    }
    (dataset / "manifest.private.json").write_text(
        json.dumps(private, indent=2, sort_keys=True), encoding="utf-8"
    )
    return dataset


class ReviewServerTests(unittest.TestCase):
    def _submit(self, workspace, form):
        body = json.dumps(form).encode()
        replies = []
        request = SimpleNamespace(
            workspace=workspace, path="/api/review", rfile=io.BytesIO(body),
            headers={"Content-Length": str(len(body))},
            _json=lambda data, status=200: replies.append(status),
        )
        server.ReviewHandler.do_POST(request)
        return replies

    def test_review_size_follows_packet_and_rejects_truncated_saves(self):
        for per_class in (24, 5):
            with self.subTest(per_class=per_class), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                samples = [{"class": name, "packet_id": f"{name}-{i}.jpg"}
                           for name in CLASSES for i in range(per_class)]
                manifest = {"class_names_ordered": list(CLASSES), "samples": samples}
                raw = json.dumps(manifest).encode()
                (root / "packet.manifest.json").write_bytes(raw)
                form = {"packet_manifest_sha256": hashlib.sha256(raw).hexdigest(),
                        "decisions": [{**s, "decision": ""} for s in samples]}
                review = root / "review.json"
                review.write_text(json.dumps(form), encoding="utf-8")
                self.assertIn(f"{len(samples)} 张", server._page(manifest, form))
                form["decisions"][0]["decision"] = "bad_box"
                self.assertEqual(self._submit(root, form), [200])
                invalid = {**form, "decisions": form["decisions"][:-1]}
                self.assertEqual(self._submit(root, invalid), [400])
                self.assertEqual(self._submit(root, {**form, "packet_manifest_sha256": "stale"}), [400])
                self.assertEqual(json.loads(review.read_bytes()), form)


class QAPacketTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dataset = make_dataset(self.root)
        self.workspace = self.root / "data" / "reviews" / "qa"

    def _prepare(self, per_class=6):
        return qa.prepare(
            self.dataset, self.workspace, per_class, "test-seed",
            data_root=self.root / "data",
        )

    def _form(self, decision="ok", reviewer="synthetic reviewer"):
        form = json.loads((self.workspace / "review.json").read_text(encoding="utf-8"))
        form["reviewer"] = reviewer
        form["reviewed_on"] = "2026-10-26"
        for row in form["decisions"]:
            row["decision"] = decision
        return form

    def _write(self, form, name="filled.json"):
        path = self.root / name
        path.write_text(json.dumps(form), encoding="utf-8")
        return path

    def test_packet_lists_every_class(self):
        result = self._prepare()
        self.assertEqual(result["status"], "PACKET_GENERATED_NOT_APPROVED")
        self.assertFalse(result["approves_anything"])
        self.assertEqual(set(result["counts_by_class"]), set(CLASSES))
        self.assertTrue((self.workspace / "index.html").is_file())

    def test_reject_legacy_or_reordered_dataset(self):
        manifest = self.dataset / "manifest.aggregate.json"
        original = json.loads(manifest.read_bytes())
        for change in ({"model_classes": 10}, {"class_names_ordered": list(reversed(CLASSES))}):
            manifest.write_text(json.dumps({**original, **change}), encoding="utf-8")
            with self.assertRaises(qa.QAError):
                self._prepare()
            self.assertFalse(self.workspace.exists())

    def test_blank_form_is_rejected(self):
        self._prepare()
        form = self._form()
        for row in form["decisions"]:
            row["decision"] = ""
        with self.assertRaises(qa.QAError):
            qa.verify(self.dataset, self.workspace, self._write(form), data_root=self.root / "data")

    def test_missing_reviewer_is_rejected(self):
        self._prepare()
        form = self._form()
        form["reviewer"] = ""
        with self.assertRaises(qa.QAError):
            qa.verify(self.dataset, self.workspace, self._write(form), data_root=self.root / "data")

    def test_partial_ok_rate_is_rejected(self):
        """Marking most samples bad must not yield an ack."""
        self._prepare()
        form = self._form()
        for row in form["decisions"][: len(form["decisions"]) // 2]:
            row["decision"] = "bad_gesture"
        with self.assertRaises(qa.QAError):
            qa.verify(self.dataset, self.workspace, self._write(form), data_root=self.root / "data")

    def test_one_class_lacking_ok_is_rejected(self):
        """A class with too few clean samples blocks the whole sign-off."""
        self._prepare()
        form = self._form()
        target = CLASSES[3]
        for row in form["decisions"]:
            if row["class"] == target:
                row["decision"] = "bad_box"
        with self.assertRaises(qa.QAError):
            qa.verify(self.dataset, self.workspace, self._write(form), data_root=self.root / "data")

    def test_duplicate_decision_is_rejected(self):
        self._prepare()
        form = self._form()
        form["decisions"].append(dict(form["decisions"][0]))
        with self.assertRaises(qa.QAError):
            qa.verify(self.dataset, self.workspace, self._write(form), data_root=self.root / "data")

    def test_swapped_packet_image_is_rejected(self):
        self._prepare()
        form = self._form()
        review = self._write(form)
        target = self.workspace / "images" / "0000.jpg"
        target.write_bytes(_jpeg("tampered"))
        with self.assertRaises(qa.QAError):
            qa.verify(self.dataset, self.workspace, review, data_root=self.root / "data")

    def test_wrong_dataset_manifest_is_rejected(self):
        self._prepare()
        form = self._form()
        agg = self.dataset / "manifest.aggregate.json"
        agg.write_bytes(agg.read_bytes() + b" ")
        with self.assertRaises(qa.QAError):
            qa.verify(self.dataset, self.workspace, self._write(form), data_root=self.root / "data")

    def test_clean_review_produces_ack_and_apply_records_it(self):
        self._prepare()
        form = self._form()
        result = qa.verify(self.dataset, self.workspace, self._write(form), data_root=self.root / "data")
        self.assertEqual(result["status"], "QA_ACKNOWLEDGED_NOT_P1_PASS")
        ack = Path(result["ack"])
        self.assertTrue(ack.is_file())

        applied = qa.apply_ack(self.dataset, ack, data_root=self.root / "data")
        self.assertEqual(applied["human_visual_decode_and_legal_qa_status"], "PASS")
        # A visual review alone must not claim full P1 acceptance.
        self.assertFalse(applied["P1_pass"])

        state = qa.status(self.dataset)
        self.assertEqual(state["human_visual_decode_and_legal_qa_status"], "PASS")
        self.assertEqual(state["human_visual_qa"]["samples_reviewed"],
                         result["samples_reviewed"])
        self.assertTrue(Path(applied["acceptance_form"]).is_file())

    def _license(self):
        path = self.root / "data" / "reviews" / "license.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "reviewer": "synthetic",
            "reviewed_on": "2026-10-26",
            "license_pdf_sha256":
                "14f4845e9c8d3de875cbac4139491da368ab1040a7f565e02894477279134d22",
            "permitted_scope": "research_only",
            "accept_terms": True,
        }), encoding="utf-8")
        return path

    def _apply_visual(self, form=None):
        self._prepare()
        form = form or self._form()
        verified = qa.verify(self.dataset, self.workspace, self._write(form),
                             data_root=self.root / "data")
        return qa.apply_ack(
            self.dataset, Path(verified["ack"]), data_root=self.root / "data"
        )

    def test_bulk_attestation_statement_is_checked(self):
        self._prepare()
        form = self._form()
        form["bulk_attestation"] = {"confirmed": True, "statement": "wrong"}
        with self.assertRaises(qa.QAError):
            qa.verify(self.dataset, self.workspace, self._write(form),
                      data_root=self.root / "data")

    def test_bulk_attestation_cannot_hide_rejected_samples(self):
        self._prepare()
        form = self._form()
        form["bulk_attestation"] = {
            "confirmed": True,
            "statement": "I reviewed every sampled image and all are OK",
        }
        form["decisions"][0]["decision"] = "bad_box"
        with self.assertRaises(qa.QAError):
            qa.verify(self.dataset, self.workspace, self._write(form),
                      data_root=self.root / "data")

    def test_p1_acceptance_requires_visual_qa_first(self):
        self._prepare()
        form = self._form()
        qa.verify(self.dataset, self.workspace, self._write(form),
                  data_root=self.root / "data")
        acceptance = {
            "schema_version": 1,
            "dataset_manifest_sha256": qa._sha256(
                self.dataset / "manifest.aggregate.json"),
            "reviewer": "synthetic",
            "accepted_on": "2026-10-26",
            "scope": "research_only_training",
            "accept_research_only_terms": True,
            "commercial_use": False,
        }
        early = self.root / "data" / "early.json"
        early.write_text(json.dumps(acceptance), encoding="utf-8")
        with self.assertRaises(qa.QAError):
            qa.accept_research_only(self.dataset, early, self._license(),
                                    data_root=self.root / "data")

    def test_p1_acceptance_records_research_only_scope(self):
        applied = self._apply_visual()
        form_path = Path(applied["acceptance_form"])
        acceptance = json.loads(form_path.read_text())
        acceptance.update({
            "dataset_manifest_sha256": qa._sha256(
                self.dataset / "manifest.aggregate.json"),
            "reviewer": "synthetic",
            "accepted_on": "2026-10-26",
            "accept_research_only_terms": True,
        })
        form_path.write_text(json.dumps(acceptance), encoding="utf-8")
        result = qa.accept_research_only(
            self.dataset, form_path, self._license(), data_root=self.root / "data"
        )
        self.assertTrue(result["P1_pass"])
        self.assertEqual(result["legal_clearance_status"], "RESEARCH_ONLY_TRAINING_ONLY")
        self.assertFalse(result["commercial_use"])

    def test_p1_acceptance_refuses_commercial_use(self):
        applied = self._apply_visual()
        form_path = Path(applied["acceptance_form"])
        acceptance = json.loads(form_path.read_text())
        acceptance.update({
            "dataset_manifest_sha256": qa._sha256(
                self.dataset / "manifest.aggregate.json"),
            "reviewer": "synthetic",
            "accepted_on": "2026-10-26",
            "accept_research_only_terms": True,
            "commercial_use": True,
        })
        form_path.write_text(json.dumps(acceptance), encoding="utf-8")
        with self.assertRaises(qa.QAError):
            qa.accept_research_only(self.dataset, form_path, self._license(),
                                    data_root=self.root / "data")

    def test_ack_cannot_be_applied_to_a_different_dataset(self):
        self._prepare()
        form = self._form()
        result = qa.verify(self.dataset, self.workspace, self._write(form), data_root=self.root / "data")
        ack = Path(result["ack"])

        other = make_dataset(self.root / "other")
        with self.assertRaises(qa.QAError):
            qa.apply_ack(other, ack, data_root=self.root / "data")

    def test_workspace_outside_data_is_refused(self):
        with self.assertRaises(qa.QAError):
            qa.prepare(
                self.dataset, self.root / "not-private", 6, "s",
                data_root=self.root / "data",
            )

    def test_existing_workspace_is_not_overwritten(self):
        self._prepare()
        with self.assertRaises(qa.QAError):
            qa.prepare(
                self.dataset, self.workspace, 6, "s",
                data_root=self.root / "data",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
