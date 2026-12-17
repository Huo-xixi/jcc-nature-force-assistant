"""Inventory-based lineup suggestions from the existing, dated S18 snapshot."""
from collections import Counter
import json
from backend.app.services.data_repository import JsonDataRepository
from vision.piece_pipeline.common import PROJECT


class Lineups:
    def __init__(self):
        self.repo=JsonDataRepository(PROJECT/'data/processed/s18_18_4')
        extra=PROJECT/'data/processed/s18_18_4/lineups_extra_20261202.json'
        if extra.is_file():
            self.repo.lineups=self.repo.lineups+json.loads(extra.read_text(encoding='utf-8'))
        self.champions={c['name']:c['id'] for c in self.repo.champions}
        manifest=json.loads((PROJECT/'vision/shop_manifest.json').read_text(encoding='utf-8-sig'))
        self.names={str(c['id']):c['name'] for c in manifest['champions']}
        self.names.update({c['id']:c['name'] for c in self.repo.champions})
        self.champions.update({name:cid for cid,name in self.names.items()})
        self.items={i['name']:i['id'] for i in self.repo.items}
        self.items.update({'反曲弓':'recurve_bow','无用大棒':'needlessly_large_rod','暴风大剑':'bf_sword'})

    def catalog(self):
        return dict(champions=[dict(id=cid,name=name) for cid,name in self.names.items()],
                    items=[dict(id=i['id'],name=i['name']) for i in self.repo.items],
                    lineup_count=len(self.repo.lineups),season='S18',version='18.4')

    def recommend(self, result, extra_champions=(), extra_items=()):
        owned=set(); inventory=Counter(); unmapped=[]
        # The same inventory used by the visible "己方棋子" panel is authoritative.
        recognized=result.get('champions')
        if recognized is None:
            recognized=Counter(r['stable_name'] for r in result.get('pieces',[]) if r.get('stable'))
        identity_ids={r.get('stable_name'):str(r['hero_id']) for r in result.get('pieces',[])
                      if r.get('stable') and r.get('hero_id') and r.get('hero_name')==r.get('stable_name')}
        for name,count in recognized.items():
            if count<=0:continue
            cid=identity_ids.get(name) or self.champions.get(name)
            if cid not in self.names:cid=self.champions.get(name)
            if cid:owned.add(cid)
            else:unmapped.append(name)
        for row in result.get('equipment',[]):
            if not row.get('stable') or row.get('consumable'):continue
            name=row['stable_name']; iid=self.items.get(name)
            if iid:inventory[iid]+=1
            else:unmapped.append(name)
        for cid in extra_champions:
            if cid not in self.names:raise ValueError('未知英雄 ID')
            owned.add(cid)
        for iid in extra_items:
            if iid not in self.repo.item_by_id:raise ValueError('未知装备 ID')
            inventory[iid]+=1
        if not owned:
            return dict(status='waiting',results=[],reason='识别到己方棋子或手动添加棋子后生成推荐。',unmapped=sorted(set(unmapped)))
        shop={r['hero_name'] for r in result.get('shop',{}).get('results',[]) if r.get('accepted')}
        suggestions=[]
        for lineup in self.repo.lineups:
            slots=lineup['champions']; ids={s['champion_id'] for s in slots}
            matched=ids&owned; members=[]; allocations=[]; remaining=inventory.copy(); needs=0
            for slot in sorted(slots,key=lambda s:not s['is_core']):
                cid=slot['champion_id']; name=self.names[cid]
                members.append(dict(name=name,owned=cid in owned,core=slot['is_core'],position=slot['position']))
                for iid in slot['recommended_item_ids']:
                    needs+=1; item=self.repo.item_by_id[iid]; recipe=Counter(item['components'])
                    if remaining[iid]>0:
                        remaining[iid]-=1; allocations.append(dict(champion=name,item=item['name'],method='直接装备'))
                    elif recipe and all(remaining[c]>=n for c,n in recipe.items()):
                        remaining.subtract(recipe); allocations.append(dict(champion=name,item=item['name'],method='可合成'))
            coverage=len(matched)/max(1,len(ids))
            item_fit=len(allocations)/max(1,needs)
            # Local compatibility score, never a win probability or current meta claim.
            score=round(70*coverage+30*item_fit,1)
            missing=[m['name'] for m in members if not m['owned']]
            suggestions.append(dict(id=lineup['id'],name=lineup['name'],score=score,members=members,
                owned_count=len(matched),total=len(ids),missing_core=[m['name'] for m in members if m['core'] and not m['owned']],
                shop_targets=[n for n in missing if n in shop],equipment=allocations,
                source_url=lineup['source_url'],unmapped_equipment=lineup.get('unmapped_equipment',[]),
                requirements=lineup.get('requirements',[]),
                reason=f'棋子覆盖 {len(matched)}/{len(ids)}；现有装备可满足 {len(allocations)}/{needs} 个配装位。'))
        suggestions.sort(key=lambda r:(-r['score'],-r['owned_count'],r['id']))
        return dict(status='ok',results=suggestions[:3],owned=[self.names[c] for c in sorted(owned)],
                    recognized=list(recognized),
                    outside_lineups=[self.names[c] for c in sorted(owned) if not any(c in {s['champion_id'] for s in l['champions']} for l in self.repo.lineups)],
                    unmapped=sorted(set(unmapped)),snapshot_date=self.repo.metadata['snapshot_date'],
                    lineup_count=len(self.repo.lineups),
                    score_note='匹配分 = 棋子覆盖70% + 装备适配30%，不是胜率；装备按每套阵容独立分配，单件不重复使用。')
