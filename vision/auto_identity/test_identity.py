"""Integrity and refusal tests; no invented real-game ground truth."""
import copy
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from .catalog import OUTPUT, build, read
from .recognize import choose_board_identity, recognize_shop
from vision.piece_pipeline.common import write_json


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.mapping = {'unit_a': dict(name='TEST_A', hero_id='1', usable=True, basis='synthetic_test_only')}

    def variants(self, label='unit_a', score=.95, second=.03):
        return [dict(top3=[dict(api_name=label, score=score), dict(api_name='other', score=second)]) for _ in range(3)]

    def test_low_scores_and_empty_do_not_become_named_labels(self):
        for variants in (self.variants(score=.5), self.variants('empty'), []):
            result = choose_board_identity(variants, self.mapping)
            self.assertEqual(result['hero_name'], 'unknown')
            self.assertIsNone(result['hero_id'])

    def test_anchor_disagreement_rejects_even_high_softmax(self):
        variants = self.variants()
        variants[1]['top3'][0]['api_name'] = 'unit_b'
        self.assertEqual(choose_board_identity(variants, self.mapping)['reason'], 'anchor_disagreement')

    def test_unmapped_and_multi_form_ids_are_not_invented(self):
        for usable in (False, None):
            mapping = copy.deepcopy(self.mapping)
            mapping['unit_a']['usable'] = usable
            result = choose_board_identity(self.variants(), mapping)
            self.assertEqual(result['reason'], 'unresolved_resource_mapping')

    def test_accepted_output_is_still_a_prediction(self):
        result = choose_board_identity(self.variants(), self.mapping)
        self.assertEqual(result['hero_name'], 'TEST_A')
        self.assertTrue(result['is_pseudo_label'])
        self.assertEqual(result['identity_origin'], 'external_model_prediction')

    def test_source_version_mismatch_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'wrong.json'
            write_json(path, dict(season_id='s17', version_id='wrong', champions=[]))
            with self.assertRaisesRegex(ValueError, 'version mismatch'):
                build(Path(temp) / 'db', source_index=path)

    def test_database_is_unique_and_ambiguous_forms_remain_unresolved(self):
        db = read(OUTPUT / 'hero_database.json')
        self.assertEqual(len(db['heroes']), 74)
        self.assertEqual(len({x['uid'] for x in db['heroes']}), 74)
        self.assertTrue(all(not x['is_pseudo_label'] for x in db['heroes']))
        for entry in db['board_class_mapping']:
            if len(entry['candidate_ids']) != 1:
                self.assertFalse(entry['usable'])

    def test_blank_and_unsupported_screens_refuse_shop_names(self):
        db = read(OUTPUT / 'hero_database.json')
        for size in ((1920, 1080), (1920, 1092)):
            result = recognize_shop(Image.new('RGB', size, 'black'), db)
            self.assertTrue(all(x['hero_id'] is None for x in result['results']))
            self.assertEqual(result['season_evidence'], 'insufficient')
        self.assertEqual(recognize_shop(Image.new('RGB', (1280, 720)), db)['status'], 'unsupported_resolution')


if __name__ == '__main__':
    unittest.main()
