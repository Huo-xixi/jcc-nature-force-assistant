"""Leakage and rejection safeguards, using synthetic fixtures only."""
import unittest
import numpy as np
from .identity_experiment import assign_partition,connected_components,calibrate,acceptance,scores,evaluate


class PilotTests(unittest.TestCase):
    def test_protected_alias_overrides_training(self):
        self.assertEqual(assign_partition(['capture1','capture2']),'protected')
        self.assertEqual(assign_partition(['capture2'],True),'protected')
        self.assertEqual(assign_partition(['capture2','capture7']),'quarantine')
        self.assertEqual(assign_partition(['capture2','capture3']),'train')

    def test_transitive_duplicate_components(self):
        groups=connected_components(4,[(0,1,0.),(1,2,0.)])
        self.assertEqual(sorted(groups),[[0,1,2],[3]])

    def test_calibration_rejects_when_target_not_met(self):
        s=dict(top=np.zeros(20,dtype=int),score=np.ones(20),margin=np.ones(20),support=np.ones(20))
        chosen,_=calibrate(s,np.ones(20,dtype=int),'nearest_reference')
        self.assertFalse(acceptance(s,chosen['threshold']).any())

    def test_unsupported_labels_count_as_wrong_acceptance(self):
        s=dict(top=np.array([0,0]),score=np.ones(2),margin=np.ones(2),support=np.ones(2))
        result=evaluate(s,np.array([0,-1]),dict(score=.5,margin=.1,support=.5))
        self.assertEqual(result['accepted_precision'],.5)
        self.assertEqual(result['unsupported_rejection_rate'],0)
        self.assertEqual(result['closed_set_accuracy'],1)

    def test_margin_compares_different_classes(self):
        model=dict(train_features=np.array([[1.,0],[1.,0],[0,1.]]),train_labels=np.array([0,0,1]),classes=np.array(['a','b']))
        result=scores(model,np.array([[1.,0]]),'nearest_reference')
        self.assertAlmostEqual(result['margin'][0],1.)
        self.assertEqual(result['top'][0],0)


if __name__=='__main__':unittest.main()
