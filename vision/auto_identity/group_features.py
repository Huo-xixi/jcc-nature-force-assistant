"""Extract penultimate appearance vectors from a COPY of the existing ONNX model."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from vision.piece_pipeline.common import PROJECT, sha256, write_json
from .catalog import OUTPUT, read


def feature_model(root, db):
    sys.path.insert(0, str(PROJECT / 'artifacts/identity_grouping_tools'))
    import onnx
    source=Path(db['board_model']['path'])
    if sha256(source)!=db['board_model']['sha256']:
        raise ValueError('Original model hash mismatch')
    dest=root/'feature_model.onnx'
    if not dest.exists():
        model=onnx.load(str(source))
        final=[n for n in model.graph.node if 'logits' in n.output]
        if len(final)!=1 or final[0].op_type!='Gemm':
            raise ValueError('Unknown model head; refusing to guess embedding output')
        name=final[0].input[0]
        model.graph.output.append(onnx.helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,[None,1280]))
        onnx.checker.check_model(model)
        onnx.save(model,str(dest))
        write_json(root/'feature_model_provenance.json',dict(source=str(source),source_sha256=sha256(source),
            copy_sha256=sha256(dest),embedding_output=name,original_weights_modified=False,
            license='PolyForm Noncommercial 1.0.0',notice='Copyright TFT Copilot contributors',
            purpose='Appearance grouping proposals; neither labels nor accuracy evidence'))
    return dest


def main(root):
    root.mkdir(parents=True,exist_ok=True)
    db=read(OUTPUT/'hero_database.json')
    path=feature_model(root,db)
    meta=read(db['board_model']['meta'])['identity']
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
    outputs=[o.name for o in session.get_outputs()]
    feature_dir=root/'features';feature_dir.mkdir(exist_ok=True)
    mean=np.array(meta['mean'],np.float32)[:,None,None]
    std=np.array(meta['std'],np.float32)[:,None,None]
    complete=set(p.stem for p in feature_dir.glob('*.npz'))
    done=0;started=time.time();last_log=0
    while True:
        files=sorted((root/'detections').glob('*.json'))
        pending=[p for p in files if p.stem not in complete]
        for file in pending:
            data=read(file);records=data['records']
            with Image.open(data['source']['path']) as opened:
                from PIL import ImageOps
                im=ImageOps.exif_transpose(opened).convert('RGB')
            arrays=[];colors=[]
            for row in records:
                x1,y1,x2,y2=row['xyxy']
                scale=float(np.clip((y2-y1)/125.,.60,1.8))
                cx,cy=(x1+x2)/2.,y2-.025*(y2-y1)
                width,height=max(1,round(180*scale)),max(1,round(205*scale))
                left,top=round(cx-90*scale),round(cy-165*scale)
                rgb=np.asarray(im.crop((left,top,left+width,top+height)),np.float32)/255.
                yy,xx=np.mgrid[:height,:width]
                anchor=np.exp(-((xx-(cx-left))**2+(yy-(cy-top))**2)/(200*scale**2)).astype(np.float32)
                arr=np.concatenate([rgb.transpose(2,0,1),anchor[None]],axis=0)
                h,w=meta['size']
                arr=cv2.resize(arr.transpose(1,2,0),(w,h),interpolation=cv2.INTER_LINEAR).transpose(2,0,1)
                arr[:3]=(arr[:3]-mean)/std
                arrays.append(arr.astype(np.float32))
                # Tight-crop colors provide a second, weaker appearance signal.
                hsv=cv2.cvtColor(np.asarray(im.crop(row['xyxy'])),cv2.COLOR_RGB2HSV)
                hist=cv2.calcHist([hsv],[0,1],None,[12,4],[0,180,0,256]).ravel()
                hist=np.sqrt(hist/max(1,hist.sum()))
                colors.append(hist)
            embeddings=[];scores=[]
            for start in range(0,len(arrays),16):
                result=session.run(outputs,{session.get_inputs()[0].name:np.stack(arrays[start:start+16])})
                indexed=dict(zip(outputs,result))
                logits=indexed['logits']
                probs=np.exp(logits-logits.max(axis=1,keepdims=True));probs/=probs.sum(axis=1,keepdims=True)
                embeddings.extend(indexed[outputs[-1]]);scores.extend(probs)
            np.savez_compressed(feature_dir/(file.stem+'.npz'),ids=np.array([r['id'] for r in records]),
                embeddings=np.array(embeddings,np.float32).reshape(-1,1280),
                probabilities=np.array(scores,np.float32).reshape(-1,len(meta['classes'])),
                colors=np.array(colors,np.float32).reshape(-1,48))
            complete.add(file.stem);done+=len(records)
            if time.time()-last_log>10:
                print(json.dumps(dict(stage='features',images=len(complete),crops_this_run=done,elapsed=round(time.time()-started,1))),flush=True)
                last_log=time.time()
        if (root/'crops.json').exists():
            expected=len(read(root/'inventory.json')['images'])
            if len(complete)==expected:
                write_json(root/'features_complete.json',dict(images=len(complete),model=str(path),classes=meta['classes']))
                print(json.dumps(dict(stage='features_complete',images=len(complete))),flush=True)
                break
        time.sleep(2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=PROJECT/'artifacts/identity_groups_20261117')
    main(p.parse_args().root)
