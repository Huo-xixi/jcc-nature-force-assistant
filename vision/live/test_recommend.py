import unittest
from .recommend import Lineups


class LineupTests(unittest.TestCase):
    def setUp(self): self.service=Lineups()

    def test_visible_inventory_is_authoritative_and_all_names_map(self):
        report=self.service.recommend(dict(champions={'卡尔玛':1,'凯特琳':1,'沃里克':2},pieces=[]))
        self.assertEqual(set(report['owned']),{'卡尔玛','凯特琳','沃里克'})
        self.assertEqual(report['unmapped'],[])
        changed=self.service.recommend(dict(champions={'奥恩':1},pieces=[]))
        self.assertEqual(changed['owned'],['奥恩'])
        self.assertNotIn('沃里克',changed['owned'])

    def test_shop_is_not_inventory(self):
        result=self.service.recommend({'shop':{'results':[dict(accepted=True,hero_name='沃里克')]}})
        self.assertEqual(result['status'],'waiting')

    def test_roster_and_shop_targets(self):
        lineup=self.service.repo.lineups[1]
        owned=[s['champion_id'] for s in lineup['champions']]
        report=self.service.recommend({},owned)
        self.assertEqual(report['results'][0]['id'],lineup['id'])
        result=dict(shop=dict(results=[dict(accepted=True,hero_name='沃里克')]))
        report=self.service.recommend(result,[c for c in owned if c!='2508'])
        row=next(r for r in report['results'] if r['id']==lineup['id'])
        self.assertIn('沃里克',row['shop_targets'])
        self.assertNotIn('沃里克',report['owned'])

    def test_no_empty_recipe_or_double_spending(self):
        lineup=self.service.repo.lineups[1]
        champions=[s['champion_id'] for s in lineup['champions']]
        report=self.service.recommend({},champions,['infinityedge'])
        row=next(r for r in report['results'] if r['id']==lineup['id'])
        self.assertEqual(len(row['equipment']),1)
        self.assertEqual(row['equipment'][0]['method'],'直接装备')

    def test_only_stable_and_known_inputs_count(self):
        report=self.service.recommend(dict(pieces=[dict(stable=False,stable_name='沃里克')]))
        self.assertEqual(report['status'],'waiting')
        with self.assertRaises(ValueError):self.service.recommend({},['bad_id'])


if __name__=='__main__':unittest.main()
