import unittest
from .core import Stable, PieceStable, region, validate_profile


class LiveTests(unittest.TestCase):
    def test_piece_stability_matches_capture11(self):
        import copy
        from vision.auto_identity.video_demo import associate
        frames=[]; tracker=PieceStable()
        for i,name in enumerate(['A','A',None,'B','B','B',None]):
            row=self.row(name or 'unknown',name is not None)
            frames.append(dict(time=i+1,records=[copy.deepcopy(row)]))
            associate(frames,1)
            actual=tracker.update([row])[0]; expected=frames[-1]['records'][0]
            self.assertEqual((actual['stable'],actual['stable_name']),
                             (expected['stable'],expected['stable_name']))

    def row(self,name='A',accepted=True):
        return dict(xyxy=[10,10,40,40],region='board',hero_name=name,accepted=accepted)

    def test_stability_resets_on_conflict_missing_and_rejection(self):
        stable=Stable()
        for i in range(3):
            row=stable.update([self.row()],'pieces')[0]
            self.assertEqual(row['stable'],i==2)
        self.assertFalse(stable.update([self.row('B')],'pieces')[0]['stable'])
        stable.update([],'pieces')
        self.assertFalse(stable.update([self.row()],'pieces')[0]['stable'])
        self.assertFalse(stable.update([self.row(accepted=False)],'pieces')[0]['stable'])

    def test_no_double_assignment_of_track(self):
        stable=Stable(); stable.update([self.row()],'pieces')
        rows=stable.update([self.row(),self.row()],'pieces')
        self.assertNotEqual(rows[0]['track_id'],rows[1]['track_id'])

    def test_equipment_keeps_duplicate_slots(self):
        stable=Stable()
        for _ in range(3):
            rows=stable.update([dict(slot=str(i),xyxy=[i*50,0,i*50+40,40],name='bow',accepted=True) for i in range(2)],'equipment')
        self.assertEqual(sum(r['stable'] for r in rows),2)
        self.assertEqual(len(stable.update([], 'equipment')),0)

    def test_region_and_bounds(self):
        profile=dict(size=[1920,1080],board=[350,300,1560,715],bench=[400,715,1490,815],
                     equipment=dict(origin=[23,121],slot=64,pitch=78,cols=1,rows=8,pad=7))
        validate_profile(profile)
        self.assertIsNone(region([100,10,150,100],profile))
        self.assertEqual(region([500,700,550,760],profile),'bench')
        profile['equipment']['rows']=20
        with self.assertRaises(ValueError): validate_profile(profile)

    def test_linear_classifier_loader_and_hybrid_gate(self):
        import numpy as np
        from vision.auto_identity.pilot_worker import load_linear_classifier, score_linear_hybrid
        from .core import DEFAULT_LINEAR_CLASSIFIER, DEFAULT_MODEL
        if not DEFAULT_LINEAR_CLASSIFIER.is_file():
            self.skipTest('Linear classifier npz not present')
        with np.load(DEFAULT_MODEL/'identity_head.npz',allow_pickle=False) as loaded:
            model={k:loaded[k] for k in loaded.files}
        clf=load_linear_classifier(DEFAULT_LINEAR_CLASSIFIER,model['classes'])
        self.assertEqual(clf['weight'].shape[0],len(model['classes']))
        # Evaluate on first 4 training vectors: should score cleanly with finite probabilities
        s=score_linear_hybrid(model,model['train_features'][:4],clf)
        self.assertEqual(len(s['top']),4)
        self.assertTrue(np.all((s['score']>=0.0)&(s['score']<=1.0)))
        self.assertTrue(np.all(np.isfinite(s['support'])))


if __name__=='__main__': unittest.main()
