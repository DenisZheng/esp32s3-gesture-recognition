"""Synthetic-only boundary checks for future licensed P1 conversion."""

import unittest

from scripts.data_contract import (
    AnnotationError,
    HAGRID34_NAMES,
    assert_subject_disjoint,
    official_gesture_rows,
    xywh_to_yolo,
)


class DatasetContractTests(unittest.TestCase):
    def test_xywh_to_yolo_normalized(self):
        self.assertEqual(xywh_to_yolo([0.1, 0.2, 0.3, 0.4]), (0.25, 0.4, 0.3, 0.4))

    def test_box_bounds_are_strict(self):
        for bbox in ([0, 0, 0, 0.5], [0.9, 0.2, 0.2, 0.4], [-0.1, 0, 0.2, 0.3], [float("nan"), 0, 0.2, 0.3]):
            with self.assertRaises(AnnotationError):
                xywh_to_yolo(bbox)

    def test_empty_or_unlabelled_hand_is_rejected(self):
        box = [0.1, 0.1, 0.4, 0.4]
        for boxes, labels in (([], []), ([box], []), ([box], ["no_hand"]),
                              ([box, box], ["palm", "unknown"])):
            with self.assertRaises(AnnotationError):
                official_gesture_rows({"bboxes": boxes, "labels": labels}, "palm")

    def test_similar_gestures_keep_their_own_ids(self):
        labels = ["peace", "two_up", "three", "three2", "three3"]
        item = {"bboxes": [[0.1, 0.1, 0.4, 0.4]] * len(labels), "labels": labels}
        rows = official_gesture_rows(item, "peace")
        self.assertEqual([int(r.split()[0]) for r in rows], [21, 28, 26, 27, 5])

    def test_hagrid34_single_and_compound_targets(self):
        boxes = [[0.1, 0.2, 0.2, 0.2], [0.5, 0.2, 0.2, 0.2]]
        single = {"bboxes": boxes, "labels": ["peace", "no_gesture"]}
        self.assertEqual([r.split()[0] for r in official_gesture_rows(single, "peace")],
                         ["21", "33"])
        self.assertEqual(len(HAGRID34_NAMES), 34)
        self.assertNotIn("no_hand", HAGRID34_NAMES)

        compound = {
            "bboxes": boxes,
            "labels": ["hand_heart", "hand_heart"],
            "united_bbox": [[0.1, 0.2, 0.6, 0.2]],
            "united_label": ["hand_heart"],
        }
        self.assertEqual(
            official_gesture_rows(compound, "hand_heart"),
            ["8 0.400000000 0.300000000 0.600000000 0.200000000"],
        )
        compound["united_bbox"] = None
        with self.assertRaises(AnnotationError):
            official_gesture_rows(compound, "hand_heart")

    def test_user_split_leakage(self):
        assert_subject_disjoint({"train": {"u-a", "u-b"}, "val": {"u-c"}, "test": {"u-d"}})
        with self.assertRaises(AnnotationError):
            assert_subject_disjoint({"train": {"u-a"}, "val": {"u-a"}, "test": {"u-d"}})


if __name__ == "__main__":
    unittest.main()
