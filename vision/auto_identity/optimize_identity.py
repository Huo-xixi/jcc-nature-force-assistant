"""Versioned reference-library optimization using reviewed training captures only.

Variants inherit the identity of their reviewed source crop, never a prediction.
Calibration variants are robustness probes, not additional independent samples.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from .catalog import read
from .group_review import ReviewStore
from .identity_experiment import normalized, load_features
from vision.piece_pipeline.common import PROJECT, sha256, write_json

PILOT=PROJECT/'artifacts/identity_pilot_20261117_v1'
GROUP=PROJECT/'artifacts/identity_groups_20261117'
VARIANTS=('original','dim_blur','bright','anchor_up','anchor_down')

def prepare(out,min_sources=2):
    if out.exists(): raise FileExistsError('Use a fresh experiment directory')
    out.mkdir(parents=True)
    store=ReviewStore(GROUP)
    blocked=set(store.groups['G0061']['members'])
    manifest=read(PILOT/'manifest.json')
    candidates=[r for r in manifest if r['partition']=='train' and r['crop_id'] not in blocked]
    classes={r['hero_id'] for r in candidates if len({s for x in candidates if x['hero_id']==r['hero_id'] for s in x['source_ids']})>=min_sources}
    train=[r for r in candidates if r['hero_id'] in classes]
    assert all(set(r['capture_groups'])<= {'capture2','capture3','capture4','capture6'} for r in train)
    assert not any(r['protected_development'] for r in train)
    for part in ('calibration','evaluation','protected'):
        rows=read(PILOT/(part+'.json'))
        assert not {r['source_sha256'] for r in train}&{r['source_sha256'] for r in rows}
        write_json(out/(part+'.json'),rows)
    write_json(out/'train.json',train)
    baseids={r['crop_id'] for r in read(PILOT/'train.json')}
    added=[r for r in train if r['crop_id'] not in baseids]
    removed=[r for r in read(PILOT/'train.json') if r['crop_id'] not in {x['crop_id'] for x in train}]
    write_json(out/'data_diff.json',dict(added=added,removed=removed,
        reason_added=f'Reviewed train-only references, >={min_sources} distinct source screenshots; no supervised classifier fitting',
        quarantined_group='G0061',blocked_crop_ids=sorted(blocked),
        reason_removed='Visual identity conflict suspected; temporary new-model exclusion, original reviews unchanged',
        original_files_modified=False,old_classes=19,new_classes=len(classes)))
    originals={str(p):sha256(p) for p in [PILOT/'identity_head.npz',PILOT/'model_config.json',PILOT/'manifest.json',store.events_path,GROUP/'review_data.json',GROUP/'feature_model.onnx']}
    for cap in (7,8):
        p=PROJECT/f'artifacts/capture{cap}_test_20261117_v1/results.json'; originals[str(p)]=sha256(p)
    write_json(out/'original_hashes.json',originals)
    write_json(out/'protocol.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
        training_captures=[2,3,4,6],calibration_capture=5,observed_development_captures=[7,8],
        selection='training-capture inner holdout + capture5 real crops and robustness variants; >=95% accepted label agreement and <=5% unsupported false acceptance',
        variants=list(VARIANTS),no_prediction_labels=True,independent_test_set=False,
        acceptance='best reference cosine, distinct-source second support, competing-hero margin',
        excluded_conflict_group='G0061',min_training_sources=min_sources))
    print(json.dumps(dict(train=len(train),classes=len(classes),added=len(added),removed=len(removed)),ensure_ascii=True),flush=True)

def extract(out,reuse=None):
    import onnxruntime as ort
    from .pilot_worker import tensors
    started=time.perf_counter()
    train=read(out/'train.json');cal=read(out/'calibration.json');allrows=train+cal
    original_count=len(allrows);cached=None;cacheids=set()
    if reuse:
        previous=read(reuse/'protocol.json')
        assert previous['variants']==list(VARIANTS)
        with np.load(reuse/'robustness_features.npz',allow_pickle=False) as z: cached={k:z[k] for k in z.files}
        for cid in {r['crop_id'] for r in allrows}:
            if set(cached['variants'][cached['ids']==cid])==set(VARIANTS):cacheids.add(cid)
    allrows=[r for r in allrows if r['crop_id'] not in cacheids]
    features=load_features(GROUP,allrows,out)
    config=read(PILOT/'model_config.json');meta=read(Path(config['meta']))['identity']
    opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
    session=ort.InferenceSession(config['feature_model'],sess_options=opt,providers=['CPUExecutionProvider'])
    # Locate moved raw sources by their recorded SHA; do not substitute lossy previews.
    missing={r['source_sha256'] for r in allrows if not Path(r['source_path']).is_file()}
    resolved={}
    if missing:
        for p in (PROJECT.parent/'jcc 截图/VideoRecords').rglob('*'):
            if p.suffix.lower() in {'.jpg','.png','.jpeg'}:
                digest=sha256(p)
                if digest in missing: resolved[digest]=p
    bysource=defaultdict(list)
    for r in allrows: bysource[r['source_sha256']].append(r)
    arrays=[];ids=[];variantids=[];allfeatures=[]
    if cached is not None:
        mask=np.array([c in cacheids for c in cached['ids']]);ids.extend(cached['ids'][mask]);variantids.extend(cached['variants'][mask]);allfeatures.extend(cached['embeddings'][mask])
    rawhashes={}
    def flush():
        if arrays:
            values=session.run([session.get_outputs()[-1].name],{session.get_inputs()[0].name:np.stack(arrays)})[0]
            allfeatures.extend(values); arrays.clear()
    for n,(digest,rows) in enumerate(bysource.items()):
        path=Path(rows[0]['source_path'])
        if not path.is_file(): path=resolved[digest]
        assert sha256(path)==digest
        rawhashes[str(path)]=digest
        with Image.open(path) as opened: image=opened.convert('RGB')
        for variant in VARIANTS:
            if variant=='original': continue
            im=image
            if variant=='dim_blur': im=ImageEnhance.Brightness(image).enhance(.82).filter(ImageFilter.GaussianBlur(.6))
            if variant=='bright': im=ImageEnhance.Brightness(image).enhance(1.15)
            records=[]
            for row in rows:
                box=list(row['xyxy'])
                if variant in ('anchor_up','anchor_down'):
                    dy=round((box[3]-box[1])*.08)*(1 if variant=='anchor_down' else -1)
                    box[1]=max(0,min(image.height-2,box[1]+dy));box[3]=max(box[1]+1,min(image.height,box[3]+dy))
                records.append(dict(id=row['crop_id'],xyxy=box))
            for row,arr in zip(rows,tensors(im,records,meta)):
                ids.append(row['crop_id']);variantids.append(variant);arrays.append(arr)
                if len(arrays)>=32: flush()
        if (n+1)%50==0: print(f'Augmented source {n+1}/{len(bysource)}',flush=True)
    flush()
    for r in allrows:
        ids.append(r['crop_id']);variantids.append('original');allfeatures.append(features[r['crop_id']])
    np.savez_compressed(out/'robustness_features.npz',ids=np.array(ids),variants=np.array(variantids),embeddings=np.asarray(allfeatures,np.float32))
    write_json(out/'augmentation_provenance.json',dict(source_hashes=rawhashes,rows=len(ids),original_rows=original_count,
        reused_features=str(reuse) if reuse else None,reused_sha256=sha256(reuse/'robustness_features.npz') if reuse else None,
        seconds=time.perf_counter()-started,identity_basis='existing human review inherited by deterministic appearance/anchor variants',
        labels_from_predictions=False,calibration_variants_not_independent=True))
    print('Features complete',len(ids),flush=True)

def reference_scores(model,x):
    """Require two distinct original source frames, never two augmentations of one crop."""
    x=normalized(np.asarray(x,np.float32));sim=x@model['train_features'].T
    values=[];seconds=[]
    for i in range(len(model['classes'])):
        indices=np.flatnonzero(model['train_labels']==i)
        if not len(indices):
            values.append(np.full(len(x),-1.));seconds.append(np.full(len(x),-1.));continue
        src=model['train_source_ids'][indices]
        per_source=np.stack([sim[:,indices[src==s]].max(axis=1) for s in np.unique(src)],axis=1)
        ordered=np.sort(per_source,axis=1)
        values.append(ordered[:,-1]);seconds.append(ordered[:,-2] if ordered.shape[1]>1 else np.full(len(x),-1.))
    values=np.stack(values,axis=1);seconds=np.stack(seconds,axis=1);order=np.argsort(-values,axis=1)
    top=order[:,0];ix=np.arange(len(x))
    return dict(top=top,score=values[ix,top],margin=values[ix,top]-values[ix,order[:,1]],support=seconds[ix,top],values=values)

def accepted(s,t):
    return (s['score']>=t['score'])&(s['margin']>=t['margin'])&(s['support']>=t['support'])&s.get('view_consensus',True)

def multiview_scores(model,views,threshold):
    """Anchor robustness: one strict view + two agreeing views; conflicts reject.

    Input is N x 3 x D (original/up/down). This adjusts feature extraction only,
    never changes YOLO detections or reference identity labels.
    """
    n,v,d=views.shape
    if v!=3:raise ValueError('Expected original/up/down views')
    flat=reference_scores(model,views.reshape(n*v,d));strict=accepted(flat,threshold).reshape(n,v)
    top=flat['top'].reshape(n,v);score=flat['score'].reshape(n,v)
    # Select a passing view first; if none passes keep a debugging candidate.
    best=np.argmax(score+strict*2,axis=1);ix=np.arange(n);candidate=top[ix,best]
    loose=(score>=.75)&(flat['support'].reshape(n,v)>=.70)&(flat['margin'].reshape(n,v)>=.04)
    votes=((top==candidate[:,None])&loose).sum(axis=1)
    conflict=(strict&(top!=candidate[:,None])).any(axis=1)
    result={k:a.reshape((n,v)+a.shape[1:])[ix,best] for k,a in flat.items()}
    result['view_consensus']=(votes>=2)&~conflict
    result['view_votes']=votes;result['selected_view']=best
    return result

def metrics(s,y,t):
    mask=accepted(s,t);known=y>=0;correct=mask&(s['top']==y)
    return dict(total=len(y),supported=int(known.sum()),accepted=int(mask.sum()),correct=int(correct.sum()),
        accepted_label_agreement=float(correct.sum()/mask.sum()) if mask.any() else None,
        unsupported_false_accepts=int((mask&~known).sum()),unsupported=int((~known).sum()),
        coverage=float(mask.mean()),top1_supported_correct=int(((s['top']==y)&known).sum()))

def fit(out):
    if (out/'model_config.json').exists(): raise FileExistsError('Frozen config exists')
    train=read(out/'train.json');cal=read(out/'calibration.json');blocked=set(read(out/'data_diff.json')['blocked_crop_ids'])
    cal=[r for r in cal if r['crop_id'] not in blocked]
    training={r['crop_id']:r for r in train};calibration={r['crop_id']:r for r in cal}
    with np.load(out/'robustness_features.npz',allow_pickle=False) as z: data={k:z[k] for k in z.files}
    trainmask=np.array([c in training for c in data['ids']]);calmask=np.array([c in calibration for c in data['ids']])
    classes=sorted({r['hero_id'] for r in train});index={c:i for i,c in enumerate(classes)};names={r['hero_id']:r['hero_name'] for r in train}
    ids=data['ids'][trainmask]
    model=dict(classes=np.array(classes),names=np.array([names[c] for c in classes]),
        train_features=normalized(data['embeddings'][trainmask]),train_labels=np.array([index[training[c]['hero_id']] for c in ids]),
        train_source_ids=np.array([training[c]['source_sha256'] for c in ids]),train_crop_ids=ids,train_variants=data['variants'][trainmask])
    cy=np.array([index.get(calibration[c]['hero_id'],-1) for c in data['ids'][calmask]])
    cs=reference_scores(model,data['embeddings'][calmask]);original=data['variants'][calmask]=='original'
    # Inner capture holdout: inspect transfer across training captures without
    # importing either development capture into fitting or threshold selection.
    cross_scores=[];cross_y=[];cross_details=[]
    row_capture={r['crop_id']:r['capture_groups'][0] for r in train}
    for capture in ('capture2','capture3','capture4','capture6'):
        held=np.array([row_capture[c]==capture for c in ids])
        keep=~held;query=held&(data['variants'][trainmask]=='original')
        if not query.any():continue
        partial={k:(v[keep] if k.startswith('train_') else v) for k,v in model.items()}
        scores_fold=reference_scores(partial,model['train_features'][query])
        present={i for i in range(len(classes)) if len(set(partial['train_source_ids'][partial['train_labels']==i]))>=2}
        targets=np.array([int(i) if i in present else -1 for i in model['train_labels'][query]])
        cross_scores.append(scores_fold);cross_y.append(targets)
        cross_details.append(dict(held_capture=capture,query_count=int(query.sum()),supported=int((targets>=0).sum())))
    xs={k:np.concatenate([s[k] for s in cross_scores]) for k in cross_scores[0]};xy=np.concatenate(cross_y)
    curves=[];best=None
    for score in (.75,.78,.80,.82,.85,.88,.90,.92):
        for margin in (.04,.06,.08,.10,.12):
            for support in (.70,.75,.80,.85):
                if support>score:continue
                t=dict(score=score,margin=margin,support=support)
                m=metrics(cs,cy,t);real=metrics({k:v[original] for k,v in cs.items()},cy[original],t)
                cross=metrics(xs,xy,t)
                entry=dict(threshold=t,robustness=m,real_calibration=real,cross_training_capture=cross);curves.append(entry)
                # Constraints apply separately to real and augmented data.
                if all(mm['accepted']>=10 and mm['accepted_label_agreement']>=.95 and mm['unsupported_false_accepts']<=.05*max(1,mm['unsupported']) for mm in (m,real)) and (not cross['accepted'] or cross['accepted_label_agreement']>=.95) and cross['unsupported_false_accepts']<=.05*max(1,cross['unsupported']):
                    key=(cross['correct']-4*(cross['accepted']-cross['correct']),m['correct']-4*(m['accepted']-m['correct']),real['correct'],m['accepted_label_agreement'],score,margin,support)
                    if best is None or key>best[0]: best=(key,entry)
    if best is None: raise ValueError('No calibration threshold passes quality constraints')
    np.savez_compressed(out/'identity_head.npz',**model)
    config=read(PILOT/'model_config.json')
    config.update(schema_version=2,selected_model='reviewed_reference_v2',threshold=best[1]['threshold'],
        head_sha256=sha256(out/'identity_head.npz'),score_semantics='cosine_similarity',
        training_protocol=dict(reference_crops=len(train),reference_variants=len(ids),
            feature_backbone='unchanged frozen existing 4channel 1280',model_selection='training capture inner holdout + capture5 real and robustness calibration',
            evaluation_used_for_fitting=False,minimum_distinct_training_sources=read(out/'protocol.json')['min_training_sources'],quarantined_group='G0061'),
        support_semantics='second best reference from a different original source screenshot',
        limitations=['capture7 and capture8 already observed development data','review selection bias remains',
            'synthetic variants are not independent labeled game data','G0061 identity unresolved; original review preserved'])
    write_json(out/'model_config.json',config)
    write_json(out/'calibration_grid.json',curves)
    write_json(out/'calibration_result.json',best[1])
    write_json(out/'inner_capture_validation.json',dict(folds=cross_details,selected=best[1]['cross_training_capture']))
    # This evaluation is performed only after configuration is frozen.
    ev=read(out/'evaluation.json'); usable=[r for r in ev if r['crop_id'] not in blocked]
    feats={}
    for r in usable:
        p=GROUP/'features'/(r['crop_id'].rsplit('_',1)[0]+'.npz')
        if r['crop_id'] not in feats:
            with np.load(p,allow_pickle=False) as z: feats.update(zip(z['ids'],z['embeddings']))
    es=reference_scores(model,np.stack([feats[r['crop_id']] for r in usable]));ey=np.array([index.get(r['hero_id'],-1) for r in usable])
    write_json(out/'evaluation_metrics.json',dict(metrics=metrics(es,ey,config['threshold']),
        excluded_conflicted_labels=len(ev)-len(usable),evaluation_is_development=True,independent_test_set=False))
    print(json.dumps(dict(threshold=config['threshold'],classes=len(classes),calibration=best[1],evaluation=read(out/'evaluation_metrics.json')),ensure_ascii=True),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','extract','fit']);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--min-sources',type=int,default=2);p.add_argument('--reuse-features',type=Path)
    a=p.parse_args()
    if a.min_sources<2:raise ValueError('At least two distinct training sources are required')
    if a.stage=='prepare':prepare(a.output.resolve(),a.min_sources)
    elif a.stage=='extract':extract(a.output.resolve(),a.reuse_features.resolve() if a.reuse_features else None)
    else:fit(a.output.resolve())
if __name__=='__main__': main()
