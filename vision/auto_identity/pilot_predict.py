"""A separate opt-in YOLO + reviewed identity pilot; existing demo remains intact."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from PIL import Image,ImageDraw,ImageFont
from .recognize import find_onnx_python
from .catalog import read
from vision.piece_pipeline.common import PROJECT,write_json
from vision.piece_pipeline.detect import run_detection


def predict(image,model_directory,output):
    start=time.perf_counter()
    detection=run_detection(image,output,device='cpu')
    request=dict(model_directory=str(Path(model_directory).resolve()),tasks=[dict(image=str(Path(image).resolve()),records=detection['records'])])
    python=find_onnx_python()
    if not python:raise RuntimeError('Existing ONNX environment unavailable')
    result=subprocess.run([str(python),'-m','vision.auto_identity.pilot_worker'],input=json.dumps(request),
        capture_output=True,text=True,encoding='utf-8',cwd=PROJECT,timeout=180,
        env=dict(os.environ,PYTHONIOENCODING='utf-8'))
    if result.returncode:raise RuntimeError(result.stderr)
    identities=json.loads(result.stdout);out=Path(detection['directory'])
    write_json(out/'identities.json',identities)
    with Image.open(out/'source.png') as opened:preview=opened.convert('RGB')
    draw=ImageDraw.Draw(preview);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
    for i,r in enumerate(identities['tasks'][0]['records']):
        x1,y1,x2,y2=r['xyxy'];color='#4bf0bd' if r['accepted'] else '#ffbe55'
        draw.rectangle((x1,y1,x2,y2),outline=color,width=3)
        label=f"#{i+1} {r['hero_name']} | 分数 {r['score']:.2f}"
        pos=(max(0,x1),max(0,y1-26));bounds=draw.textbbox(pos,label,font=font)
        draw.rectangle(bounds,fill='#102033');draw.text(pos,label,font=font,fill=color)
    preview.save(out/'identity_preview.jpg',quality=94)
    write_json(out/'timing.json',dict(total_seconds=time.perf_counter()-start,
        identity=identities['total_seconds'],includes_cold_start=True,
        note='Score is not a calibrated probability; full-image identity ground truth is incomplete'))
    return dict(directory=str(out),detections=detection['count'],accepted=sum(r['accepted'] for r in identities['tasks'][0]['records']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('image',type=Path)
    p.add_argument('--model-directory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(predict(a.image,a.model_directory,a.output),ensure_ascii=True))
