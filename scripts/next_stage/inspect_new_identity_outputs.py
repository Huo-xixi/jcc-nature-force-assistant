"""Create real query/reference contact sheets; labels remain predictions."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from vision.piece_pipeline.common import PROJECT,write_json

def run(result_dir,model_dir):
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    data=read(result_dir/'results.json');config=read(model_dir/'model_config.json');group=Path(config['source_group_root'])
    with np.load(model_dir/'identity_head.npz',allow_pickle=False) as z:model={k:z[k] for k in z.files}
    candidates=[]
    for i,f in enumerate(data['frames']):
        for j,r in enumerate(f['records']):
            if r['accepted'] and not r['baseline_accepted']:candidates.append((i,j,r))
    selected=[]
    for name in sorted({r['hero_name'] for _,_,r in candidates}):
        items=[x for x in candidates if x[2]['hero_name']==name]
        # Lowest accepted score is a challenging example, not best-looking selection.
        selected.append(min(items,key=lambda x:x[2]['score']))
    selected=selected[:24]
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19);small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    sheet=Image.new('RGB',(980,65+len(selected)*175),'#102033');d=ImageDraw.Draw(sheet)
    d.text((15,10),'新增名字：每个输出英雄中相似度最低的示例 | 预测查询 / 审核参考1 / 审核参考2',font=font,fill='white')
    records=[]
    for n,(i,j,r) in enumerate(selected):
        with np.load(result_dir/'features'/f'{i:04d}.npz',allow_pickle=False) as z:
            v=z['view_embeddings'][j] if 'view_embeddings' in z.files else z['embeddings'][j:j+1]
        v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
        sims=(v@model['train_features'].T).max(axis=0);label=int(np.flatnonzero(model['classes']==r['hero_id'])[0])
        order=np.argsort(-sims);refs=[];sources=set()
        for ix in order:
            if model['train_labels'][ix]!=label or model['train_source_ids'][ix] in sources:continue
            refs.append((str(model['train_crop_ids'][ix]),float(sims[ix])));sources.add(model['train_source_ids'][ix])
            if len(refs)==2:break
        paths=[result_dir/r['crop']]+[group/'crops'/(cid+'.png') for cid,_ in refs]
        yy=65+n*175
        d.text((10,yy),f"{r['hero_name']} {r['score']:.3f}",font=font,fill='#7aebc7')
        d.text((10,yy+30),data['frames'][i]['name']+f" #{r['number']}",font=small,fill='white')
        for col,p in enumerate(paths):
            with Image.open(p) as im:tile=ImageOps.contain(im.convert('RGB'),(200,135))
            x=285+col*225;sheet.paste(tile,(x+(200-tile.width)//2,yy))
            d.text((x,yy+140),'模型预测' if col==0 else f'审核参考 {refs[col-1][1]:.3f}',font=small,fill='white')
        records.append(dict(frame=data['frames'][i]['name'],number=r['number'],predicted_name=r['hero_name'],score=r['score'],reference_crops=refs,is_ground_truth=False))
    sheet.save(result_dir/'新增名字与参考图对照.jpg',quality=94);write_json(result_dir/'visual_inspection_samples.json',records)
    print(str(result_dir/'新增名字与参考图对照.jpg'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--result',type=Path,required=True);p.add_argument('--model',type=Path,required=True);a=p.parse_args();run(a.result.resolve(),a.model.resolve())
