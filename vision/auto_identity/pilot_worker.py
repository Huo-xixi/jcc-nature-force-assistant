"""ONNX feature worker for the reviewed-label pilot; no downloads or label writes.

Preprocessing derived from TFT Copilot: Copyright TFT Copilot contributors,
PolyForm Noncommercial 1.0.0. See THIRD_PARTY_NOTICES.md.
"""
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image,ImageOps
from .identity_experiment import normalized,scores,acceptance
from vision.piece_pipeline.common import sha256


def tensors(image,records,meta):
    mean=np.array(meta['mean'],np.float32)[:,None,None];std=np.array(meta['std'],np.float32)[:,None,None]
    result=[]
    for row in records:
        x1,y1,x2,y2=row['xyxy']
        if not all(np.isfinite([x1,y1,x2,y2])) or not 0<=x1<x2<=image.width or not 0<=y1<y2<=image.height:
            raise ValueError('Invalid input bounding box')
        scale=float(np.clip((y2-y1)/125.,.60,1.8));cx,cy=(x1+x2)/2.,y2-.025*(y2-y1)
        width,height=max(1,round(180*scale)),max(1,round(205*scale))
        left,top=round(cx-90*scale),round(cy-165*scale)
        rgb=np.asarray(image.crop((left,top,left+width,top+height)),np.float32)/255.
        yy,xx=np.mgrid[:height,:width]
        anchor=np.exp(-((xx-(cx-left))**2+(yy-(cy-top))**2)/(200*scale**2)).astype(np.float32)
        arr=np.concatenate([rgb.transpose(2,0,1),anchor[None]],axis=0)
        h,w=meta['size'];arr=cv2.resize(arr.transpose(1,2,0),(w,h),interpolation=cv2.INTER_LINEAR).transpose(2,0,1)
        arr[:3]=(arr[:3]-mean)/std;result.append(arr.astype(np.float32))
    return result


def load_runtime(model_directory):
    root=Path(model_directory)
    config=json.loads((root/'model_config.json').read_text(encoding='utf-8'))
    for path,digest in [(root/'identity_head.npz',config['head_sha256']),
                        (Path(config['feature_model']),config['feature_model_sha256']),
                        (Path(config['meta']),config['meta_sha256'])]:
        if sha256(path)!=digest:raise ValueError('Model integrity mismatch: '+str(path))
    with np.load(root/'identity_head.npz',allow_pickle=False) as loaded:model={k:loaded[k] for k in loaded.files}
    meta=json.loads(Path(config['meta']).read_text(encoding='utf-8'))['identity']
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    session=ort.InferenceSession(config['feature_model'],sess_options=opts,providers=['CPUExecutionProvider'])
    return config,model,meta,session


def load_linear_classifier(classifier_path, model_classes=None):
    path=Path(classifier_path)
    with np.load(path,allow_pickle=False) as loaded:
        clf={k:loaded[k] for k in loaded.files}
    if model_classes is not None:
        if [str(c) for c in clf['classes'].tolist()]!=[str(c) for c in model_classes.tolist()]:
            raise ValueError('Linear classifier classes do not match identity head classes')
    return dict(
        path=str(path),
        sha256=sha256(path),
        weight=clf['weight'].astype(np.float32),
        bias=clf['bias'].astype(np.float32),
        classes=clf['classes'],
        names=clf['names'],
        prob_threshold=float(clf['prob_threshold']),
        cosine_threshold=float(clf['cosine_threshold']),
    )


def score_linear_hybrid(model, matrix, clf):
    x=normalized(np.asarray(matrix,np.float32))
    logits=x@clf['weight'].T+clf['bias'][None,:]
    logits=logits-logits.max(axis=1,keepdims=True)
    exp_l=np.exp(logits)
    probs=exp_l/np.maximum(exp_l.sum(axis=1,keepdims=True),1e-12)
    order=np.argsort(-probs,axis=1)
    top=order[:,0]
    ix=np.arange(len(x))
    top_prob=probs[ix,top]
    margin=top_prob-probs[ix,order[:,1]] if probs.shape[1]>1 else top_prob
    ref_x=normalized(model['train_features'].astype(np.float32))
    ref_y=model['train_labels'].astype(np.int64)
    sims=x@ref_x.T
    cos_sim=np.empty(len(x),np.float32)
    for i in range(len(x)):
        mask=ref_y==top[i]
        cos_sim[i]=float(sims[i,mask].max()) if mask.any() else -1.0
    accepted=(top_prob>=clf['prob_threshold'])&(cos_sim>=clf['cosine_threshold'])
    return dict(top=top,score=top_prob,margin=margin,support=cos_sim,accepted=accepted)


def run(request, runtime=None, linear_classifier=None):
    start=time.perf_counter()
    config,model,meta,session=runtime or load_runtime(request['model_directory'])
    load_seconds=time.perf_counter()-start
    output_name=session.get_outputs()[-1].name;responses=[]
    for task in request['tasks']:
        t=time.perf_counter()
        features=[];views=None
        if task.get('features_input'):
            with np.load(task['features_input'],allow_pickle=False) as cached:
                if cached['ids'].tolist()!=[r['id'] for r in task['records']]:raise ValueError('Feature cache IDs mismatch')
                features=list(cached['embeddings'])
                if len(features)!=len(task['records']) or not np.isfinite(features).all():raise ValueError('Invalid feature cache')
                if config.get('query_views'):views=cached['view_embeddings']
        else:
            with Image.open(task['image']) as im:image=ImageOps.exif_transpose(im).convert('RGB')
            arrays=tensors(image,task['records'],meta)
            if config.get('query_views') and linear_classifier is None:
                for direction in (-1,1):
                    shifted=[]
                    for r in task['records']:
                        box=list(r['xyxy']);dy=round((box[3]-box[1])*.08)*direction
                        box[1]=max(0,min(image.height-2,box[1]+dy));box[3]=max(box[1]+1,min(image.height,box[3]+dy))
                        shifted.append(dict(r,xyxy=box))
                    arrays.extend(tensors(image,shifted,meta))
            for i in range(0,len(arrays),16):
                features.extend(session.run([output_name],{session.get_inputs()[0].name:np.stack(arrays[i:i+16])})[0])
            if features and config.get('query_views') and linear_classifier is None:
                views=np.asarray(features,np.float32).reshape(3,len(task['records']),-1).transpose(1,0,2)
                features=list(views[:,0])
        extraction_seconds=time.perf_counter()-t;predictions=[]
        classifier_seconds=0.0
        if features:
            matrix=np.asarray(features,np.float32)
            if linear_classifier is not None:
                t_clf=time.perf_counter()
                s=score_linear_hybrid(model,matrix,linear_classifier)
                classifier_seconds=time.perf_counter()-t_clf
                accepted=s['accepted']
                score_sem='linear_softmax_prob'
                support_sem='predicted_class_max_reference_cosine'
                pass_reason='hybrid_linear_threshold_passed'
                reject_reason='insufficient_linear_prob_or_cosine_support'
            else:
                if config['selected_model']=='reviewed_reference_v2':
                    from .optimize_identity import reference_scores,multiview_scores
                    s=multiview_scores(model,views,config['threshold']) if views is not None else reference_scores(model,matrix)
                else:
                    s=scores(model,matrix,config['selected_model'])
                accepted=acceptance(s,config['threshold'])&s.get('view_consensus',True)
                score_sem=config['score_semantics']
                support_sem=config.get('support_semantics','best reference cosine')
                pass_reason='pilot_threshold_passed'
                reject_reason='insufficient_score_margin_or_reference_support'
            for i,r in enumerate(task['records']):
                j=int(s['top'][i]);ok=bool(accepted[i])
                predictions.append(dict(id=r['id'],xyxy=r['xyxy'],hero_id=str(model['classes'][j]) if ok else None,
                    hero_name=str(model['names'][j]) if ok else 'unknown',accepted=ok,
                    score=float(s['score'][i]),margin=float(s['margin'][i]),reference_similarity=float(s['support'][i]),
                    score_semantics=score_sem,candidate_name=str(model['names'][j]),
                    support_semantics=support_sem,
                    agreeing_views=int(s['view_votes'][i]) if 'view_votes' in s else 1,
                    identity_origin='model_prediction',is_ground_truth=False,
                    reason=pass_reason if ok else reject_reason))
            if task.get('features_output'):
                extra={'view_embeddings':views} if views is not None else {}
                np.savez_compressed(task['features_output'],ids=np.array([r['id'] for r in task['records']]),embeddings=matrix,**extra)
        responses.append(dict(image=task['image'],records=predictions,count=len(predictions),
            features_reused=bool(task.get('features_input')),
            feature_seconds=extraction_seconds,classifier_seconds=classifier_seconds,
            total_seconds=time.perf_counter()-t))
    return dict(tasks=responses,model_load_seconds=load_seconds,total_seconds=time.perf_counter()-start,
                provider='CPUExecutionProvider',
                selected_model='hybrid_linear_cosine_v2' if linear_classifier is not None else config['selected_model'])


if __name__=='__main__':
    json.dump(run(json.load(sys.stdin)),sys.stdout,ensure_ascii=True)
