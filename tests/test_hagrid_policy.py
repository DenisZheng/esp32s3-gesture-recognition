"""34 类数据源顺序和组合框必须与固定上游一致。"""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.data_contract import CLASS_NAMES, HAGRID_COMPOUND_GESTURES
from scripts.hagrid_policy import PolicyError, read_policy, validate_requested_sources


class SourcePolicyTests(unittest.TestCase):
    def test_each_source_has_its_own_class(self):
        policy = read_policy()
        self.assertEqual(policy["raw_sources"], list(CLASS_NAMES))
        self.assertEqual(set(policy["compound_sources"]), HAGRID_COMPOUND_GESTURES)
        self.assertEqual(len(policy["compound_sources"]), 7)
        validate_requested_sources(("peace", "two_up", "fist", "hand_heart", "three3"))

    def test_unknown_and_duplicate_sources_rejected(self):
        for sources in ((), ("no_hand",), ("one", "one"), ("two",), ("five",)):
            with self.subTest(sources=sources), self.assertRaises(PolicyError):
                validate_requested_sources(sources)

    def test_modified_source_order_or_compound_policy_is_rejected(self):
        original = read_policy()
        changes = {
            "raw_sources": list(reversed(CLASS_NAMES)),
            "compound_sources": original["compound_sources"][:-1],
            "model_class_count": 10,
            "no_hand_is_model_class": True,
            "source_commit": "0" * 40,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            for key, value in changes.items():
                path.write_text(json.dumps({**original, key: value}), encoding="utf-8")
                with self.subTest(field=key), self.assertRaises(PolicyError):
                    read_policy(path)
