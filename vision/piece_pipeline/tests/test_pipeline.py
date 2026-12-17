"""Data-integrity tests. Synthetic review labels exist ONLY in temporary fixtures."""
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from vision.piece_pipeline.common import sha256, write_json, read_json, capture_group
from vision.piece_pipeline.detect import bounded_box
from vision.piece_pipeline.identity import export_classification, save_review


class BoundsTests(unittest.TestCase):
    def test_source_group_uses_frame_name_before_experiment_folder(self):
        self.assertEqual(capture_group('D:/p/yolo_capture45_release/images/val/capture1_frame_00061.jpg'), 'capture1')
        self.assertEqual(capture_group('D:/p/VideoRecords/第六次采集/frames_6/frame_00001.jpg'), 'capture6')
        self.assertEqual(capture_group('D:/p/uploads/123.png'), 'unknown')

    def test_clamps_outside_without_empty_or_reversed_boxes(self):
        self.assertEqual(bounded_box([-10.1, -1, 120.5, 90.1], 100, 80), [0, 0, 100, 80])
        self.assertEqual(bounded_box([1.9, 2.1, 8.2, 10.9], 100, 80), [1, 2, 9, 11])
        for box in ([110, 0, 120, 5], [8, 4, 1, 10], [0, 0, 0, 2], [float('nan'), 0, 2, 3], [0, 0, float('inf'), 4]):
            self.assertIsNone(bounded_box(box, 100, 80))


class ReviewExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='golden_SYNTHETIC_tests_')
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def fixture(self, name, group, color):
        folder = self.root / 'detections' / name
        folder.mkdir(parents=True)
        source = folder / 'source.png'
        Image.new('RGB', (16, 16), color).save(source)
        crop = folder / 'crop.png'
        Image.open(source).crop((0, 0, 8, 8)).save(crop)
        record = dict(id=name + '_001', crop='crop.png', crop_sha256=sha256(crop), source_image=str(source),
            source_sha256=sha256(source), source_group=group, xyxy=[0, 0, 8, 8])
        write_json(folder / 'detections.json', dict(records=[record]))
        return dict(run_id=name, crop_id=record['id'], hero_id='', hero_name='SYNTHETIC_TEST_A',
                    reviewer='automated synthetic fixture only', confirmed=True, crop_is_valid=True)

    def test_unconfirmed_and_stale_crops_are_rejected(self):
        data = self.fixture('a', 'capture2', 'red')
        with self.assertRaises(ValueError):
            save_review(self.root, {**data, 'confirmed': False})
        save_review(self.root, data)
        Image.new('RGB', (8, 8), 'blue').save(self.root / 'detections/a/crop.png')
        with self.assertRaises(ValueError):
            export_classification(self.root)

    def test_empty_export_never_creates_training_truth(self):
        data = export_classification(self.root)
        self.assertEqual(data['approved_unique_crops'], 0)
        self.assertFalse(data['training_ready'])

    def test_unknown_source_stays_in_review_only(self):
        data = self.fixture('a', 'unknown_unverified_match', 'red')
        save_review(self.root, data)
        exported = export_classification(self.root)
        self.assertEqual(exported['split_counts'], {'review_only': 1})
        self.assertFalse(exported['training_ready'])

    def test_protected_val_and_grouped_minimal_experiment(self):
        for name, group, color, label in [('a', 'capture1', 'red', 'A'), ('b', 'capture2', 'blue', 'A'),
                                          ('c', 'capture1', 'green', 'B'), ('d', 'capture2', 'yellow', 'B')]:
            data = self.fixture(name, group, color)
            data['hero_name'] = 'SYNTHETIC_TEST_' + label
            if group == 'capture1':
                with self.assertRaises(ValueError):
                    save_review(self.root, {**data, 'source_group': 'capture2'})
            save_review(self.root, data)
        exported = export_classification(self.root)
        self.assertTrue(exported['training_ready'])
        self.assertEqual(exported['split_counts'], {'val': 2, 'train': 2})
        snapshot = read_json(Path(exported['directory']) / 'review_events_snapshot.json')
        self.assertEqual(len(snapshot), 4)

    def test_catalog_id_name_mismatch_rejected(self):
        data = self.fixture('a', 'capture2', 'red')
        with self.assertRaises(ValueError):
            save_review(self.root, {**data, 'hero_id': '1500', 'hero_name': 'INVALID_TEST_NAME'})


if __name__ == '__main__':
    unittest.main()
