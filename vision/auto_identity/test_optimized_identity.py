import unittest
import numpy as np
from .optimize_identity import reference_scores, accepted, multiview_scores

class ReferenceEvidenceTest(unittest.TestCase):
    def model(self, sources):
        return dict(classes=np.array(['a','b']),
            train_features=np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.]],np.float32),
            train_labels=np.array([0,0,1,1]),train_source_ids=np.array(sources))

    def test_augmented_copies_are_not_independent_support(self):
        scores=reference_scores(self.model(['same','same','b1','b2']),[[1,0]])
        self.assertEqual(scores['top'][0],0)
        self.assertFalse(accepted(scores,dict(score=.8,margin=.1,support=.7))[0])

    def test_two_distinct_sources_supply_support(self):
        scores=reference_scores(self.model(['a1','a2','b1','b2']),[[1,0]])
        self.assertTrue(accepted(scores,dict(score=.8,margin=.1,support=.7))[0])

    def test_ambiguous_heroes_return_unknown(self):
        scores=reference_scores(self.model(['a1','a2','b1','b2']),[[1,1]])
        self.assertFalse(accepted(scores,dict(score=.6,margin=.04,support=.6))[0])

    def test_opposite_and_zero_embeddings_return_unknown(self):
        scores=reference_scores(self.model(['a1','a2','b1','b2']),[[-1,-1],[0,0]])
        self.assertFalse(accepted(scores,dict(score=.75,margin=.04,support=.7)).any())

    def test_normalization_and_batch_consistency(self):
        m=self.model(['a1','a2','b1','b2']);s=reference_scores(m,[[8,0],[0,3]])
        np.testing.assert_array_equal(s['top'],[0,1]);np.testing.assert_allclose(s['score'],1.)
        for i,x in enumerate(([8,0],[0,3])):
            single=reference_scores(m,[x])
            self.assertEqual(single['support'][0],s['support'][i])

    def test_multiview_can_recover_an_anchor_shift(self):
        m=self.model(['a1','a2','b1','b2'])
        s=multiview_scores(m,np.array([[[1,1],[1,0],[1,.1]]],np.float32),dict(score=.85,margin=.1,support=.85))
        self.assertTrue(accepted(s,dict(score=.85,margin=.1,support=.85))[0])
        self.assertEqual(s['view_votes'][0],2)

    def test_multiview_confident_conflict_rejects(self):
        m=self.model(['a1','a2','b1','b2'])
        s=multiview_scores(m,np.array([[[1,0],[1,0],[0,1]]],np.float32),dict(score=.85,margin=.1,support=.85))
        self.assertFalse(accepted(s,dict(score=.85,margin=.1,support=.85))[0])

    def test_multiview_one_supporting_view_is_insufficient(self):
        m=self.model(['a1','a2','b1','b2'])
        s=multiview_scores(m,np.array([[[1,0],[0,0],[0,0]]],np.float32),dict(score=.85,margin=.1,support=.85))
        self.assertFalse(accepted(s,dict(score=.85,margin=.1,support=.85))[0])

    def test_absent_class_in_inner_holdout_is_supported(self):
        m=self.model(['a1','a2','b1','b2'])
        for key in ('train_features','train_labels','train_source_ids'):m[key]=m[key][:2]
        s=reference_scores(m,[[0,1]])
        self.assertFalse(accepted(s,dict(score=.85,margin=.1,support=.85))[0])

if __name__=='__main__':unittest.main()
