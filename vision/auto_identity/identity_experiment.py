"""Auditable, capture-separated pilot using only explicitly reviewed identity labels.

No original data is modified. The held-out capture is development evaluation,
not a claim of an independent game test. Frozen features inherit the noncommercial
TFT Copilot notice in THIRD_PARTY_NOTICES.md.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

from .group_review import ReviewStore
from .catalog import read
from vision.piece_pipeline.common import PROJECT, DEFAULT_OUTPUT, sha256, write_json

GROUP_ROOT=PROJECT/'artifacts/identity_groups_20261117'
POLICY={'capture1':'protected','capture2':'train','capture3':'train','capture4':'train',
        'capture5':'calibration','capture6':'train','capture7':'evaluation'}


def normalized(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def image_signature(path, size=(48,48)):
    with Image.open(path) as opened:
        im=ImageOps.exif_transpose(opened).convert('RGB')
        pixels=np.asarray(im)
        digest=hashlib.sha256(str(im.size).encode()+pixels.tobytes()).hexdigest()
        small=np.asarray(im.resize(size,Image.Resampling.BILINEAR),dtype=np.float32)/255
        gray=cv2.resize(cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY),(32,32)).astype(np.float32)
        dct=cv2.dct(gray)[:8,:8].ravel()[1:]
        return dict(bits=dct>np.median(dct),thumb=small,aspect=im.width/im.height,pixels=digest)


def near_pairs(signatures, max_mae, aspect_tolerance):
    """Conservative pixel-level near-duplicate audit, not semantic similarity."""
    if not signatures:return []
    bits=np.stack([s['bits'] for s in signatures]);pairs=[]
    for i,s in enumerate(signatures):
        candidates=np.flatnonzero(np.count_nonzero(bits[i+1:]!=s['bits'],axis=1)<=4)+i+1
        for j in candidates:
            t=signatures[j]
            if abs(np.log(s['aspect']/t['aspect']))>aspect_tolerance:continue
            mae=float(np.mean(np.abs(s['thumb']-t['thumb'])))
            if s['pixels']==t['pixels'] or mae<=max_mae:
                pairs.append((i,int(j),mae))
    return pairs


def connected_components(n,pairs):
    parent=list(range(n))
    def find(x):
        while x!=parent[x]:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for a,b,*_ in pairs:
        a,b=find(a),find(b)
        if a!=b:parent[b]=a
    groups=defaultdict(list)
    for i in range(n):groups[find(i)].append(i)
    return list(groups.values())


def assign_partition(captures, protected=False):
    if protected or 'capture1' in captures:return 'protected'
    partitions={POLICY.get(c,'quarantine') for c in captures}
    return next(iter(partitions)) if len(partitions)==1 else 'quarantine'


def audit(root,output):
    if output.exists():raise FileExistsError('Choose a new output directory; past experiments are immutable')
    output.mkdir(parents=True)
    # Freeze allocation BEFORE any model results are examined.
    write_json(output/'split_policy.json',dict(capture_assignment=POLICY,min_train_crops=8,min_train_sources=4,
        near_duplicate_phash_distance=4,crop_mae=.045,source_mae=.025,
        cross_partition_duplicates='quarantine every nonprotected member',
        within_partition_crop_duplicates='one representative per same-identity component',
        original_files_modified=False,independent_test_set=False,
        calibration_purpose='model choice and rejection threshold only',
        evaluation_purpose='one held-out capture development assessment; never fit or tune'))
    store=ReviewStore(root);ledger_hash=sha256(store.events_path)
    approved=store.export();write_json(output/'review_snapshot.json',approved)
    inv=read(root/'inventory.json');all_crops={r['id']:r for r in read(root/'crops.json')}
    historical_path=DEFAULT_OUTPUT/'audit/verified_historical_manifest.csv'
    import csv
    historical=list(csv.DictReader(historical_path.open(encoding='utf-8-sig')))
    protected_hashes={r['image_sha256'] for r in historical if r['split']=='val'}
    assert len(protected_hashes)==30, 'Historical development split changed; inspect before continuing'
    originals={str(store.events_path):ledger_hash,str(root/'review_data.json'):store.manifest_hash,
        str(root/'feature_model.onnx'):sha256(root/'feature_model.onnx')}
    provenance=read(root/'feature_model_provenance.json')
    assert originals[str(root/'feature_model.onnx')]==provenance['copy_sha256']
    assert sha256(provenance['source'])==provenance['source_sha256']
    originals[provenance['source']]=provenance['source_sha256']
    detector=read(root/'detection_summary.json')
    assert sha256(detector['model'])==detector['model_sha256']
    originals[detector['model']]=detector['model_sha256']
    for h in historical:
        for key in ('image','label','source_image','source_label'):
            p=h.get(key)
            if p and Path(p).is_file():originals[p]=sha256(p)
    rows=[];signatures=[];errors=[];seen=set()
    for r in approved['approved_crops']:
        cid=r['crop_id']
        if cid in seen:raise ValueError('Reviewed crop assigned more than once: '+cid)
        seen.add(cid);base=store.records[cid];occ=[all_crops[c] for c in r['occurrence_ids']]
        captures=sorted({c for v in occ for c in v['capture_groups']})
        protected=r['protected_development'] or any(v['source_sha256'] in protected_hashes for v in occ)
        row=dict(r,source_ids=sorted({v['source_id'] for v in occ}),source_path=base['source_path'],
            source_sha256=base['source_sha256'],xyxy=base['xyxy'],capture_groups=captures,
            original_partition=assign_partition(captures,protected),partition=assign_partition(captures,protected),
            exclusion_reasons=[],quality_flags=base['quality_flags'],localization_confidence=base['confidence'])
        try:
            assert sha256(root/r['crop'])==r['crop_sha256']
            sig=image_signature(root/r['crop'])
            x1,y1,x2,y2=base['xyxy']
            assert 0<=x1<x2<=base['width'] and 0<=y1<y2<=base['height']
            with Image.open(root/r['crop']) as im:assert im.size==(x2-x1,y2-y1)
        except Exception as e:
            # Fail closed: corrupted data must not silently enter an experiment.
            errors.append(dict(crop_id=cid,error=str(e)));continue
        originals[str(root/r['crop'])]=r['crop_sha256'];rows.append(row);signatures.append(sig)
    if errors:
        write_json(output/'integrity_errors.json',errors);raise ValueError('Crop integrity audit failed')
    print('Verified reviewed crops; checking all raw-source hashes and cross-capture similarity',flush=True)
    source_sigs=[]
    for src in inv['images']:
        assert sha256(src['path'])==src['sha256'],src['path']
        originals[src['path']]=src['sha256']
        source_sigs.append(image_signature(src['path'],(128,72)))
    source_pairs=near_pairs(source_sigs,.025,.02)
    source_bad=set();source_links=[]
    for a,b,mae in source_pairs:
        left,right=inv['images'][a],inv['images'][b]
        pa=assign_partition(left['capture_groups'],left['protected_development'])
        pb=assign_partition(right['capture_groups'],right['protected_development'])
        if pa!=pb:
            source_bad.update([left['id'],right['id']])
            source_links.append(dict(source_a=left['id'],source_b=right['id'],mae=mae,partitions=[pa,pb]))
    for r in rows:
        if set(r['source_ids']) & source_bad and r['partition']!='protected':
            r['partition']='quarantine';r['exclusion_reasons'].append('cross_partition_near_duplicate_source')
    pairs=near_pairs(signatures,.045,.10)
    duplicates=[]
    for comp in connected_components(len(rows),pairs):
        if len(comp)<2:continue
        members=[rows[i] for i in comp]
        partitions={r['original_partition'] for r in members};heroes={r['hero_id'] for r in members}
        reason='cross_partition_near_duplicate_crop' if len(partitions)>1 else 'within_partition_near_duplicate_crop'
        if len(heroes)>1:reason='near_duplicate_identity_conflict_needs_review'
        keep=None
        if len(partitions)==1 and len(heroes)==1:
            keep=max(members,key=lambda r:(r['localization_confidence'],r['crop_id']))['crop_id']
        for r in members:
            if r['crop_id']!=keep and r['partition']!='protected':
                r['partition']='quarantine';r['exclusion_reasons'].append(reason)
        duplicates.append(dict(crop_ids=[r['crop_id'] for r in members],hero_ids=sorted(heroes),
                               partitions=sorted(partitions),reason=reason,retained=keep))
    # Eligibility depends only on training availability, never evaluation correctness.
    stats=[];eligible=set()
    for hid in sorted({r['hero_id'] for r in rows}):
        items=[r for r in rows if r['hero_id']==hid];train=[r for r in items if r['partition']=='train']
        sources={s for r in train for s in r['source_ids']}
        ok=len(train)>=8 and len(sources)>=4
        if ok:eligible.add(hid)
        stats.append(dict(hero_id=hid,name=items[0]['hero_name'],total=len(items),
            by_capture=dict(Counter(c for r in items for c in r['capture_groups'])),
            by_partition=dict(Counter(r['partition'] for r in items)),train_sources=len(sources),
            train_captures=sorted({c for r in train for c in r['capture_groups']}),eligible=ok,
            limitation='single_capture_training' if ok and len({c for r in train for c in r['capture_groups']})<2 else
                ('insufficient_training_samples' if not ok else None)))
    for r in rows:
        r['supported_identity']=r['hero_id'] in eligible
        r['used_for_fitting']=r['partition']=='train' and r['supported_identity']
    fit=[r for r in rows if r['used_for_fitting']]
    assert fit and all(not r['protected_development'] and 'capture1' not in r['capture_groups'] for r in fit)
    for key in ('source_ids','crop_sha256'):
        sets=[]
        for part in ('train','calibration','evaluation','protected'):
            vals=set()
            for r in rows:
                if r['partition']==part:vals.update(r[key] if isinstance(r[key],list) else [r[key]])
            sets.append(vals)
        assert all(not sets[i]&sets[j] for i in range(4) for j in range(i+1,4)),key
    assert sha256(store.events_path)==ledger_hash,'User review changed during audit; start a fresh experiment'
    for part in ('train','calibration','evaluation','protected','quarantine'):
        write_json(output/(part+'.json'),[r for r in rows if r['partition']==part and (part!='train' or r['used_for_fitting'])])
    write_json(output/'insufficient_training.json',[r for r in rows if r['partition']=='train' and not r['used_for_fitting']])
    write_json(output/'manifest.json',rows)
    write_json(output/'class_statistics.json',stats)
    write_json(output/'duplicate_audit.json',dict(crop_components=duplicates,cross_partition_source_pairs=source_links,
        method='pHash distance <=4 plus RGB thumbnail MAE and aspect check; heuristic, not proof of distinct games'))
    write_json(output/'original_hashes.json',originals)
    write_json(output/'audit_summary.json',dict(review_revision=store.revision,approved_crops=len(rows),heroes=len(stats),
        eligible_heroes=len(eligible),fit_crops=len(fit),partition_counts=dict(Counter(r['partition'] for r in rows)),
        historical_dev_images=len(protected_hashes),raw_images_verified=len(inv['images']),
        crop_duplicate_components=len(duplicates),source_cross_partition_links=len(source_links),
        integrity_errors=errors,independent_test_set=False,original_files_modified=False,
        limitations=['Capture folders are not verified independent matches',
            'Review sample selection used the same frozen feature extractor: selection bias remains',
            'No exhaustive identity or star/equipment/angle coverage; no automatic identities are ground truth']))
    print(json.dumps(read(output/'audit_summary.json'),ensure_ascii=True),flush=True)


def load_features(root,rows,output):
    needed={r['crop_id'] for r in rows};features={};hashes={}
    for source in sorted({c.rsplit('_',1)[0] for c in needed}):
        file=root/'features'/(source+'.npz');hashes[str(file)]=sha256(file)
        with np.load(file,allow_pickle=False) as f:
            for cid,emb in zip(f['ids'],f['embeddings']):
                if str(cid) in needed:features[str(cid)]=emb
    assert set(features)==needed and all(np.isfinite(v).all() for v in features.values())
    write_json(output/'feature_cache_hashes.json',hashes)
    return features


def scores(model,x,kind):
    x=normalized(np.asarray(x,np.float32))
    similarity=x@model['train_features'].T
    class_similarity=np.stack([similarity[:,model['train_labels']==i].max(axis=1) for i in range(len(model['classes']))],axis=1)
    if kind=='nearest_reference':values=class_similarity
    else:
        logits=x@model['weight'].T+model['bias']
        values=np.exp(logits-logits.max(axis=1,keepdims=True));values/=values.sum(axis=1,keepdims=True)
    order=np.argsort(-values,axis=1)
    top=order[:,0];first=values[np.arange(len(x)),top];second=values[np.arange(len(x)),order[:,1]]
    support=class_similarity[np.arange(len(x)),top]
    return dict(top=top,score=first,margin=first-second,support=support,order=order,values=values)


def acceptance(s,threshold):
    return (s['score']>=threshold['score']) & (s['margin']>=threshold['margin']) & (s['support']>=threshold['support'])


def calibrate(s,y,kind):
    # Empirical precision is a development constraint, never a calibrated probability guarantee.
    best=None;curve=[]
    for score in ([.70,.75,.80,.85,.88,.90,.92,.94,.96] if kind=='nearest_reference' else [.35,.5,.65,.75,.85,.9,.95,.98]):
        for margin in ([0,.01,.02,.04,.06,.08,.10] if kind=='nearest_reference' else [0,.05,.1,.2,.3]):
            threshold=dict(score=score,margin=margin,support=.75)
            mask=acceptance(s,threshold);n=int(mask.sum());correct=int(((s['top']==y)&mask).sum())
            precision=correct/n if n else None
            entry=dict(threshold=threshold,accepted=n,correct=correct,precision=precision,total=len(y))
            curve.append(entry)
            if n>=10 and precision>=.95:
                key=(n,precision,score,margin)
                if best is None or key>best[0]:best=(key,entry)
    chosen=best[1] if best else dict(threshold=dict(score=2.,margin=2.,support=2.),accepted=0,correct=0,precision=None,total=len(y),reason='no_calibration_setting_met_target')
    return chosen,curve


def evaluate(s,y,threshold):
    accepted=acceptance(s,threshold);known=y>=0;right=s['top']==y
    def ratio(a,b):return float(a/b) if b else None
    return dict(total=len(y),supported=int(known.sum()),unsupported=int((~known).sum()),
        closed_set_correct=int((right&known).sum()),closed_set_accuracy=ratio((right&known).sum(),known.sum()),
        accepted=int(accepted.sum()),correct_accepted=int((right&accepted).sum()),
        accepted_precision=ratio((right&accepted).sum(),accepted.sum()),coverage=ratio(accepted.sum(),len(y)),
        supported_correct_accepted_rate=ratio((right&accepted).sum(),known.sum()),
        unsupported_rejected=int((~known&~accepted).sum()),unsupported_rejection_rate=ratio((~known&~accepted).sum(),(~known).sum()))


def train(root,output):
    if (output/'identity_head.npz').exists():
        raise FileExistsError('Trained experiment already exists; use a new output for another run')
    import torch
    torch.set_num_threads(4);torch.manual_seed(20261117);np.random.seed(20261117)
    started=time.perf_counter()
    rows=read(output/'manifest.json');features=load_features(root,rows,output)
    train_rows=read(output/'train.json');cal_rows=read(output/'calibration.json')
    classes=sorted({r['hero_id'] for r in train_rows});index={c:i for i,c in enumerate(classes)}
    names={r['hero_id']:r['hero_name'] for r in rows}
    def xy(items):
        return normalized(np.stack([features[r['crop_id']] for r in items])),np.array([index.get(r['hero_id'],-1) for r in items],dtype=np.int64)
    x,y=xy(train_rows);cx,cy=xy(cal_rows)
    xt=torch.tensor(x);yt=torch.tensor(y)
    head=torch.nn.Linear(x.shape[1],len(classes));optimizer=torch.optim.AdamW(head.parameters(),lr=.04,weight_decay=.01)
    counts=np.bincount(y,minlength=len(classes));weights=torch.tensor((len(y)/(len(classes)*counts)).astype(np.float32))
    losses=[]
    for step in range(250):
        optimizer.zero_grad();loss=torch.nn.functional.cross_entropy(head(xt),yt,weight=weights)
        loss.backward();optimizer.step()
        if step%25==0 or step==249:losses.append(dict(step=step+1,loss=float(loss.detach())))
    model=dict(classes=np.array(classes),names=np.array([names[c] for c in classes]),
        train_features=x,train_labels=y,train_crop_ids=np.array([r['crop_id'] for r in train_rows]),
        weight=head.weight.detach().numpy(),bias=head.bias.detach().numpy())
    comparison={};grids={}
    for kind in ('nearest_reference','linear_head'):
        s=scores(model,cx,kind);chosen,curve=calibrate(s,cy,kind)
        comparison[kind]=dict(calibration=evaluate(s,cy,chosen['threshold']),threshold=chosen['threshold'])
        grids[kind]=curve
    # Model choice depends exclusively on the calibration capture.
    selected=max(comparison,key=lambda k:(comparison[k]['calibration']['correct_accepted']-4*(comparison[k]['calibration']['accepted']-comparison[k]['calibration']['correct_accepted']),comparison[k]['calibration']['closed_set_accuracy'] or 0))
    config=dict(schema_version=1,selected_model=selected,threshold=comparison[selected]['threshold'],
        game='金铲铲之战',season='自然之力',identity_origin='human_review_trained_model_prediction',
        score_semantics='uncalibrated_softmax' if selected=='linear_head' else 'cosine_similarity',
        source_group_root=str(root.resolve()),feature_model=str((root/'feature_model.onnx').resolve()),
        feature_model_sha256=sha256(root/'feature_model.onnx'),
        meta=str((PROJECT.parent/'TFT-Copilot-Test/vision/onnx/meta.json').resolve()),
        review_revision=read(output/'audit_summary.json')['review_revision'],
        training_protocol=dict(seed=20261117,steps=250,optimizer='AdamW',lr=.04,weight_decay=.01,
            class_weight='inverse_training_frequency',feature_backbone='frozen_existing_4channel_1280',
            model_selection='capture5_calibration_only',evaluation_used_for_fitting=False),
        limitations=['development pilot, not independent-game accuracy','review selection bias','unknown rejection has limited unseen-hero coverage'])
    np.savez_compressed(output/'identity_head.npz',**model)
    config['head_sha256']=sha256(output/'identity_head.npz')
    config['meta_sha256']=sha256(config['meta'])
    write_json(output/'model_config.json',config)
    frozen_hash=sha256(output/'model_config.json')
    write_json(output/'calibration_grid.json',grids)
    write_json(output/'training_log.json',dict(losses=losses,fit_rows=len(train_rows),classes=len(classes),
        elapsed_seconds=time.perf_counter()-started,comparison=comparison,selected=selected))
    # Only now inspect held-out evaluation predictions. No post-evaluation tuning.
    ev_rows=read(output/'evaluation.json');ex,ey=xy(ev_rows)
    result={kind:evaluate(scores(model,ex,kind),ey,comparison[kind]['threshold']) for kind in comparison}
    s=scores(model,ex,selected);mask=acceptance(s,config['threshold']);predictions=[]
    for i,r in enumerate(ev_rows):
        top=int(s['top'][i]);candidate=classes[top]
        predictions.append(dict(crop_id=r['crop_id'],source_path=r['source_path'],crop=r['crop'],xyxy=r['xyxy'],
            true_id=r['hero_id'],true_name=r['hero_name'],supported=r['supported_identity'],
            candidate_id=candidate,candidate_name=names[candidate],hero_id=candidate if mask[i] else None,
            hero_name=names[candidate] if mask[i] else 'unknown',accepted=bool(mask[i]),
            score=float(s['score'][i]),margin=float(s['margin'][i]),support=float(s['support'][i]),
            correct=bool(mask[i] and candidate==r['hero_id']),origin='model_prediction_not_ground_truth'))
    confusion=Counter((r['true_name'],r['candidate_name']) for r in predictions if r['true_id']!=r['candidate_id'])
    per_class=[]
    for hid in sorted({r['hero_id'] for r in ev_rows}):
        rr=[p for p in predictions if p['true_id']==hid]
        per_class.append(dict(hero_id=hid,name=names[hid],supported=hid in index,n=len(rr),
            top1_correct=sum(p['candidate_id']==hid for p in rr),accepted=sum(p['accepted'] for p in rr),
            correct_accepted=sum(p['correct'] for p in rr)))
    write_json(output/'evaluation_predictions.json',predictions)
    write_json(output/'evaluation_metrics.json',dict(evaluation_kind='capture7_held_out_development',independent_test_set=False,
        selected_model=selected,models=result,per_class=per_class,
        confusions=[dict(true=a,predicted=b,count=n) for (a,b),n in confusion.most_common()],
        frozen_config_sha256=frozen_hash,no_post_evaluation_tuning=True))
    assert sha256(output/'model_config.json')==frozen_hash
    print(json.dumps(dict(selected=selected,evaluation=result,seconds=time.perf_counter()-started),ensure_ascii=True),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','train'])
    p.add_argument('--root',type=Path,default=GROUP_ROOT);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();(audit if a.stage=='audit' else train)(a.root,a.output)


if __name__=='__main__':main()
