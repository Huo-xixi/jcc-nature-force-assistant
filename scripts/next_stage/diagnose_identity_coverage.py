"""Read-only coverage diagnostics; no generated predictions become labels."""
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
def read(p): return json.loads(p.read_text(encoding='utf-8'))

for capture in (7,8):
    data=read(ROOT/f'artifacts/capture{capture}_test_20261117_v1/results.json')
    rows=[r for f in data['frames'] for r in f['records']]
    print('capture',capture,'total',len(rows))
    for score in (.9,.85,.82,.8,.78,.75):
        for margin in (.1,.06,.04):
            n=sum(r['score']>=score and r['margin']>=margin and r['reference_similarity']>=.75 for r in rows)
            print(score,margin,n,round(n/len(rows)*100,2))
pilot=ROOT/'artifacts/identity_pilot_20261117_v1'
rows=read(pilot/'insufficient_training.json')
for hid in sorted({r['hero_id'] for r in rows}):
    rr=[r for r in rows if r['hero_id']==hid]
    print('fewshot',rr[0]['hero_name'],len(rr),len({s for r in rr for s in r['source_ids']}))
grid=read(pilot/'calibration_grid.json')['nearest_reference']
print('calibration admissible', [x for x in grid if x['precision'] and x['precision']>=.95 and x['threshold']['margin']==.04])
