"""Safety invariants for explicit group review using isolated synthetic fixtures."""
import tempfile
from pathlib import Path
import unittest
from PIL import Image

from .group_review import ReviewStore
from vision.piece_pipeline.common import write_json,sha256


class GroupReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        (self.root/'crops').mkdir()
        records={}
        for i,cid in enumerate(['a','b','c']):
            file=self.root/'crops'/f'{cid}.png'
            Image.new('RGB',(12,12),(i*50,100,0)).save(file)
            records[cid]=dict(id=cid,crop=f'crops/{cid}.png',crop_sha256=sha256(file),
                occurrence_ids=[cid],capture_groups=['capture1' if cid=='a' else 'capture2'],
                protected_development=cid=='a')
        groups=[dict(id='G1',members=['a','b'],status='pending',hero_id=None,hero_name=None),
                dict(id='G2',members=['c'],status='pending',hero_id=None,hero_name=None)]
        write_json(self.root/'review_data.json',dict(records=records,groups=groups,catalog=[dict(hero_id='test',name='测试')]))
        write_json(self.root/'summary.json',{})
        self.store=ReviewStore(self.root)

    def tearDown(self): self.temp.cleanup()

    def act(self,action,gid='G1',**extra):
        return self.store.mutate(dict(action=action,group_id=gid,revision=self.store.revision,**extra))

    def test_unreviewed_and_same_without_name_never_export(self):
        self.assertEqual(self.store.export()['approved_crops'],[])
        self.act('confirm_same',confirmed=True,reviewer='test')
        self.assertEqual(self.store.export()['approved_crops'],[])

    def test_no_approval_without_explicit_confirmation(self):
        with self.assertRaises(ValueError): self.act('approve_identity',hero_id='test',reviewer='test')
        self.assertFalse(self.store.events_path.exists())

    def test_split_and_move_preserve_members_and_revoke_identity(self):
        self.act('approve_identity',confirmed=True,reviewer='test',hero_id='test')
        dest=self.act('split',selected=['a'])['group_id']
        self.assertEqual(self.store.groups['G1']['status'],'pending')
        self.act('move',gid=dest,selected=['a'],target_group='G2')
        all_ids=[c for g in self.store.groups.values() for c in g['members']]
        self.assertCountEqual(all_ids,['a','b','c'])
        self.assertEqual(self.store.export()['approved_crops'],[])

    def test_protected_capture_survives_review_and_restart(self):
        self.act('approve_identity',confirmed=True,reviewer='test',hero_id='test')
        store=ReviewStore(self.root)
        rows=store.export()['approved_crops']
        self.assertTrue(next(r for r in rows if r['crop_id']=='a')['protected_development'])
        self.assertTrue(all(r['training_split']=='unassigned' for r in rows))

    def test_stale_page_rejected(self):
        self.act('reset')
        with self.assertRaises(ValueError):
            self.store.mutate(dict(action='reset',group_id='G1',revision=0))

    def test_changed_crop_cannot_be_approved(self):
        (self.root/'crops/a.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):self.act('approve_identity',confirmed=True,reviewer='test',hero_id='test')

    def test_reset_revokes_export(self):
        self.act('approve_identity',confirmed=True,reviewer='test',hero_id='test')
        self.assertEqual(len(self.store.export()['approved_crops']),2)
        self.act('reset')
        self.assertEqual(self.store.export()['approved_crops'],[])

    def test_changed_approved_crop_cannot_be_exported(self):
        self.act('approve_identity',confirmed=True,reviewer='test',hero_id='test')
        (self.root/'crops/a.png').write_bytes(b'changed_after_approval')
        with self.assertRaises(ValueError):self.store.export()

    def test_unknown_hero_and_foreign_crop_rejected(self):
        with self.assertRaises(ValueError):self.act('approve_identity',confirmed=True,reviewer='test',hero_id='absent')
        with self.assertRaises(ValueError):self.act('split',selected=['c'])

    def test_exclusion_preserves_remaining_approval_and_files(self):
        self.act('approve_identity',confirmed=True,reviewer='test',hero_id='test')
        reviewed=self.store.groups['G1']['reviewed_utc']
        prefix=self.store.events_path.read_bytes()
        self.act('exclude',selected=['b'],confirmed=True,reviewer='test',reason='Wrong crop')
        loaded=ReviewStore(self.root)
        self.assertEqual(loaded.groups['G1']['members'],['a'])
        self.assertEqual(loaded.groups['G1']['reviewed_utc'],reviewed)
        self.assertEqual([r['crop_id'] for r in loaded.export()['approved_crops']],['a'])
        self.assertCountEqual([c for g in loaded.groups.values() for c in g['members']],['a','b','c'])
        self.assertTrue((self.root/'crops/b.png').exists())
        self.assertTrue(self.store.events_path.read_bytes().startswith(prefix))
        rejected=next(g for g in loaded.groups.values() if g['status']=='rejected')
        self.assertIsNone(rejected['hero_id'])

    def test_exclude_all_and_invalid_requests(self):
        for extra in [dict(selected=['a']),dict(selected=['c'],confirmed=True,reviewer='test',reason='x'),
                      dict(selected=['a','a'],confirmed=True,reviewer='test',reason='x')]:
            with self.assertRaises(ValueError):self.act('exclude',**extra)
        self.act('exclude',selected=['a','b'],confirmed=True,reviewer='test',reason='Not usable')
        self.assertEqual(self.store.groups['G1']['status'],'rejected')
        self.assertEqual(len(self.store.groups),2)


if __name__=='__main__':unittest.main()
