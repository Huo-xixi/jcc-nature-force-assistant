"""Tests of automatic evidence refusal; synthetic fixtures are not accuracy tests."""
import copy
import tempfile
import unittest
from pathlib import Path

from .diagnose import audit_mapping, decide_shop_evidence, export_diagnostics


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.heroes = [dict(hero_id='1', name='测试甲', cost=1, compatible_api_names=['unit_a'])]
        self.readings = [dict(text='测试甲', score=.98), dict(text='测试甲', score=.96)]
        self.artwork = dict(accepted=True, hero_id='1')

    def test_agreement_remains_shop_evidence_and_never_becomes_board_truth(self):
        result = decide_shop_evidence(self.readings, self.artwork, self.heroes)
        self.assertTrue(result['accepted'])
        self.assertTrue(result['is_pseudo_label'])
        self.assertFalse(result['board_identity_inferred'])

    def test_high_artwork_score_does_not_override_low_ocr(self):
        self.readings[0]['score'] = .70
        self.assertFalse(decide_shop_evidence(self.readings, self.artwork, self.heroes)['accepted'])

    def test_no_fuzzy_name_is_promoted(self):
        for reading in self.readings:
            reading['text'] = '测试申'
        self.assertFalse(decide_shop_evidence(self.readings, self.artwork, self.heroes)['accepted'])

    def test_text_views_and_artwork_must_agree(self):
        changed = copy.deepcopy(self.readings)
        changed[1]['text'] = '测试乙'
        self.assertFalse(decide_shop_evidence(changed, self.artwork, self.heroes)['accepted'])
        self.artwork['hero_id'] = '2'
        self.assertFalse(decide_shop_evidence(self.readings, self.artwork, self.heroes)['accepted'])

    def test_same_name_with_multiple_ids_is_rejected(self):
        self.heroes.append(dict(hero_id='2', name='测试甲'))
        self.assertFalse(decide_shop_evidence(self.readings, self.artwork, self.heroes)['accepted'])

    def test_metadata_swapped_name_is_reported(self):
        db = dict(heroes=self.heroes, board_class_mapping=[dict(api_name='unit_a', name='测试乙',
                                                             hero_id='1', usable=True)])
        report = audit_mapping(db, dict(classes=['unit_a', 'empty']),
                               [dict(apiName='unit_a', name='测试甲', cost=1)])
        self.assertEqual(report['inconsistencies'], 1)
        self.assertEqual(report['missing_classes'], ['empty'])

    def test_existing_output_is_never_overwritten(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'existing'
            target.mkdir()
            marker = target / 'keep.txt'
            marker.write_text('keep', encoding='utf-8')
            db = dict(board_model=dict(meta='unused', meta_sha256='hash', upstream=temp),
                      sources=dict(class_names_sha256='hash'))
            data = dict(automatic_identity=dict(database_sha256='hash'))
            with patch('vision.auto_identity.diagnose.sha256', return_value='hash'), \
                 patch('vision.auto_identity.diagnose.read', side_effect=[data, db, dict(identity={})]):
                with self.assertRaises(FileExistsError):
                    export_diagnostics(Path(temp) / 'run', output=target)
            self.assertEqual(marker.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
