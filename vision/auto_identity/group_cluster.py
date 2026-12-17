"""Conservative visual groups for human review; no group is a true identity label."""
import argparse
from collections import Counter
from pathlib import Path
import json
import math

import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
import torch

from .catalog import OUTPUT,read
from vision.piece_pipeline.common import PROJECT,sha256,write_json


def cluster(root,threshold=.88,max_group=48):
    if (root/'review_data.json').exists():
        raise FileExistsError('Existing grouping is immutable; choose a fresh output or resume review')
    feature_meta=read(root/'features_complete.json')
    records=read(root/'crops.json')
    db=read(OUTPUT/'hero_database.json')
    mapping={x['api_name']:x for x in db['board_class_mapping']}
    by_id={r['id']:r for r in records}
    vectors={};probs={}
    for file in sorted((root/'features').glob('*.npz')):
        with np.load(file) as data:
            for cid,emb,col,prob in zip(data['ids'],data['embeddings'],data['colors'],data['probabilities']):
                emb=emb/max(1e-12,np.linalg.norm(emb));col=col/max(1e-12,np.linalg.norm(col))
                vectors[str(cid)]=np.concatenate([math.sqrt(.90)*emb,math.sqrt(.10)*col])
                probs[str(cid)]=prob
    if set(vectors)!=set(by_id): raise ValueError('Feature coverage does not match detected crops')
    # Collapse only byte-identical crops; every source occurrence remains in the manifest.
    hashes={}
    for row in records:
        hashes.setdefault(row['crop_sha256'],[]).append(row['id'])
    representatives=[]
    for ids in hashes.values():
        ids.sort(key=lambda cid:(bool(by_id[cid]['quality_flags']),-by_id[cid]['confidence'],-by_id[cid]['sharpness'],cid))
        r=dict(by_id[ids[0]])
        r['occurrence_ids']=ids
        r['capture_groups']=sorted({g for cid in ids for g in by_id[cid]['capture_groups']})
        r['protected_development']=any(by_id[cid]['protected_development'] for cid in ids)
        prob=probs[r['id']];order=np.argsort(prob)[::-1][:3]
        r['name_candidates']=[dict(api_name=feature_meta['classes'][int(i)],
            name=mapping.get(feature_meta['classes'][int(i)],{}).get('name'),score=float(prob[i])) for i in order]
        representatives.append(r)
    representatives.sort(key=lambda r:(bool(r['quality_flags']),-r['confidence'],-min(r['sharpness'],2000),r['id']))
    ids=[r['id'] for r in representatives]
    matrix=np.stack([vectors[cid] for cid in ids])
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    features=torch.tensor(matrix,device=device)
    available=torch.ones(len(ids),device=device,dtype=torch.bool)
    groups=[]
    while bool(available.any()):
        seed=int(torch.nonzero(available,as_tuple=False)[0].item())
        sim=features@features[seed]
        candidates=torch.nonzero(available & (sim>=threshold),as_tuple=False).flatten()
        # A bad/tiny crop is not automatically pooled with clean references.
        seed_bad=bool(representatives[seed]['quality_flags'])
        indices=[i for i in candidates.tolist() if bool(representatives[i]['quality_flags'])==seed_bad]
        indices.sort(key=lambda i:(-float(sim[i]),i))
        indices=indices[:max_group]
        if seed not in indices: indices=[seed]+indices[:max_group-1]
        # A member must agree with the chosen seed; no transitive chaining.
        available[indices]=False
        members=[ids[i] for i in indices]
        votes=Counter()
        for i in indices:
            top=representatives[i]['name_candidates'][0]
            if top['name'] and top['score']>=.55:
                votes[top['name']]+=1
        suggestion=votes.most_common(1)
        name=suggestion[0][0] if suggestion and suggestion[0][1]>=max(1,len(members)*.6) else None
        groups.append(dict(id=f'G{len(groups)+1:04d}',members=members,seed=ids[seed],
            min_seed_similarity=min(float(sim[i]) for i in indices),suggested_name=name,
            suggestion_basis='unverified_external_model_vote' if name else 'visual_similarity_only',
            candidate_votes=dict(votes),status='pending',hero_name=None,hero_id=None,
            quality_warning=seed_bad,captures=sorted({g for i in indices for g in representatives[i]['capture_groups']})))
        if len(groups)%100==0:
            print(json.dumps(dict(stage='cluster',groups=len(groups),remaining=int(available.sum()))),flush=True)
    group_centers=np.stack([matrix[ids.index(g['seed'])] for g in groups])
    centers=torch.tensor(group_centers,device=device)
    for start in range(0,len(groups),256):
        sim=(centers[start:start+256]@centers.T).cpu().numpy()
        for offset,row in enumerate(sim):
            index=start+offset; row[index]=-1
            order=np.argsort(row)[::-1][:4]
            groups[index]['related']=[dict(group_id=groups[int(i)]['id'],similarity=float(row[i])) for i in order if row[i]>.65]
    groups.sort(key=lambda g:(g['quality_warning'],-len(g['captures']),-len(g['members']),g['id']))
    data=dict(schema_version=1,season='自然之力',manifest_kind='machine_proposals_pending_human_review',
        records={r['id']:r for r in representatives},groups=groups,
        catalog=[dict(hero_id=h['hero_id'],name=h['name']) for h in db['heroes']],
        method=dict(features='existing_4channel_identity_penultimate_1280_plus_tight_crop_color',
                    weights=dict(embedding=.90,color=.10),seed_cosine_threshold=threshold,
                    max_group_size=max_group,exact_crop_duplicates_collapsed=True,
                    groups_are_identity_ground_truth=False,training_started=False))
    write_json(root/'review_data.json',data)
    inv=read(root/'inventory.json')
    summary=dict(raw_images=inv['raw_files'],unique_images=inv['unique_images'],detections=len(records),
        unique_crop_images=len(representatives),duplicate_crop_occurrences=len(records)-len(representatives),
        groups=len(groups),multi_image_groups=sum(len(g['members'])>1 for g in groups),
        singletons=sum(len(g['members'])==1 for g in groups),suggested_names=sum(bool(g['suggested_name']) for g in groups),
        captures=inv['per_capture'],all_seven_present=inv['all_seven_present'],
        manifest_sha256=sha256(root/'review_data.json'),reviewed_groups=0,training_started=False,
        independent_test_set=False,protected_capture1=True)
    write_json(root/'summary.json',summary)
    (root/'contacts').mkdir(exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    # One sheet per group for direct visual inspection and offline use.
    for group in groups:
        members=group['members'];columns=8;tw,th=144,168
        sheet=Image.new('RGB',(columns*tw,45+math.ceil(len(members)/columns)*th),'#102033')
        draw=ImageDraw.Draw(sheet)
        draw.text((12,8),f"{group['id']} | {len(members)} 张 | 候选：{group['suggested_name'] or '未命名'} | 待审核",font=font,fill='white')
        for number,cid in enumerate(members):
            r=data['records'][cid]
            with Image.open(root/r['crop']) as opened: tile=ImageOps.contain(opened.convert('RGB'),(134,130))
            x=number%columns*tw;y=45+number//columns*th
            sheet.paste(tile,(x+(tw-tile.width)//2,y))
            draw.text((x+4,y+131),f"{number+1} {r['capture']} ×{len(r['occurrence_ids'])}",font=font,fill='white')
        sheet.save(root/'contacts'/(group['id']+'.jpg'),quality=90)
    print(json.dumps(summary,ensure_ascii=True),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=PROJECT/'artifacts/identity_groups_20261117')
    p.add_argument('--threshold',type=float,default=.88)
    a=p.parse_args();cluster(a.root,a.threshold)
