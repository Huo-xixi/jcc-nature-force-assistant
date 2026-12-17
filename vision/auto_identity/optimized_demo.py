"""Loopback demo for a pinned, reviewed reference model. No label writes."""
import argparse,base64,json,mimetypes,os,subprocess,threading,uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote,urlsplit
from PIL import Image
from .catalog import read
from .recognize import find_onnx_python
from .capture_test import preview
from vision.piece_pipeline.common import PROJECT,write_json
from vision.piece_pipeline.detect import load_detector,run_detection

PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>GoldenSpatulaAI 棋子识别演示</title>
<style>body{background:#fff;color:#111;font:16px/1.7 Arial,'Microsoft YaHei',sans-serif;max-width:1400px;margin:25px auto;padding:0 25px}h1{margin-bottom:5px;letter-spacing:-.03em}.muted{color:#666}.mode{border-left:5px solid #111;padding:10px 14px;background:#f4f4f4;margin:14px 0}button,input{font:inherit;padding:10px;background:#fff;color:#111;border:1px solid #111;border-radius:4px}button{cursor:pointer}button:disabled{opacity:.4}.panel{border:1px solid #d5d5d5;padding:18px;margin:18px 0}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px}article{padding:12px;background:#fff;border:1px solid #d5d5d5;border-radius:4px}article.named{border-color:#111}article img{width:100%;height:145px;object-fit:contain}article b,small{display:block}b{color:#111}#preview{width:100%;max-height:750px;object-fit:contain;border:1px solid #d5d5d5}#status{white-space:pre-wrap;color:#444}</style>
<h1>GoldenSpatulaAI · 棋子身份识别演示</h1><div class="muted">自然之力 · YOLO 检测 + 身份特征匹配</div>
<div class="panel"><b id="model">正在读取模型…</b></div>
<div class="panel"><input id="file" type="file" accept="image/*"><button id="run" disabled>运行检测与身份识别</button><div id="status">选择一张游戏截图即可运行，无需填写英雄标签。</div></div>
<h2 id="summary"></h2><img id="preview" alt="完整检测画面" hidden><div id="gallery" class="grid"></div>
<script>
const $=s=>document.querySelector(s);let file;
fetch('/api/state').then(r=>r.json()).then(s=>{$('#model').textContent=s.classes+' 个英雄 · '+s.model_version+(s.score_threshold?(' · 高可信门槛 '+s.score_threshold.toFixed(2)): '');}).catch(e=>$('#status').textContent=e.message);
$('#file').onchange=()=>{file=$('#file').files[0];$('#run').disabled=!file};
$('#run').onclick=async()=>{if(!file)return;$('#run').disabled=true;$('#status').textContent='正在检测棋子并匹配身份，请稍候…';try{const image_base64=await new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result);r.onerror=reject;r.readAsDataURL(file)});const response=await fetch('/api/detect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image_base64})});const result=await response.json();if(!response.ok)throw Error(result.error);$('#summary').textContent=`检测 ${result.count} 个 · 名字 ${result.accepted} 个 · unknown ${result.count-result.accepted} 个`;$('#preview').src=result.preview;$('#preview').hidden=false;$('#gallery').replaceChildren();for(const r of result.records){const c=document.createElement('article');c.className=r.accepted?'named':'';const im=document.createElement('img');im.src=r.crop_url;im.alt='棋子 '+r.number;const title=document.createElement('b');title.textContent='#'+r.number+' '+r.hero_name;const score=document.createElement('small');score.textContent='匹配相似度 '+r.score.toFixed(3);const support=document.createElement('small');support.textContent='第二参考支持 '+r.reference_similarity.toFixed(3);c.append(im,title,score,support);$('#gallery').append(c)}$('#status').textContent='完成。结果已保存；预测没有写回训练标签。';}catch(e){$('#status').textContent='运行失败：'+e.message}finally{$('#run').disabled=false}};
</script></html>'''

def handler(model_dir,reports,score_threshold=None,candidate_score_threshold=None):
    import numpy as np
    config=read(model_dir/'model_config.json');runtime=model_dir/'demo_runtime';runtime.mkdir(exist_ok=True)
    detector=None;lock=threading.Lock();artifact_root=(PROJECT/'artifacts').resolve()
    with np.load(model_dir/'identity_head.npz',allow_pickle=False) as z:class_count=len(z['classes'])
    def url(path):return '/artifacts/'+path.resolve().relative_to(artifact_root).as_posix()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,data,status=200):
            raw=json.dumps(data,ensure_ascii=False).encode('utf-8');self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            path=unquote(urlsplit(self.path).path)
            if path=='/api/state':
                items=[]
                for report in reports:
                    s=read(report/'results.json')['summary'];items.append(dict(label=s['capture_label'],url=url(report/(s['capture_label']+'测试.html')),accepted=s['accepted'],total=s['detections'],coverage=round(100*s['accepted_fraction'],2)))
                note = ('候选展示模式：相似度 ≥ %.2f 的结果显示为候选身份，覆盖率不等于准确率。' % candidate_score_threshold) if candidate_score_threshold is not None else '严格模式：证据不足的棋子返回 unknown。'
                return self.reply(dict(api_version='optimized_identity_v1',classes=class_count,model_version=model_dir.name,score_threshold=score_threshold,candidate_score_threshold=candidate_score_threshold,mode_note=note,reports=items))
            if path=='/':raw=PAGE.encode('utf-8');mime='text/html; charset=utf-8'
            elif path.startswith('/artifacts/'):
                file=(artifact_root/path[len('/artifacts/'):]).resolve()
                if not file.is_relative_to(artifact_root) or file.suffix.lower() not in {'.html','.jpg','.png','.jpeg','.webp','.csv','.md'} or not file.is_file():return self.reply(dict(error='Not found'),404)
                raw=file.read_bytes();mime=mimetypes.guess_type(file)[0] or 'application/octet-stream'
            else:return self.reply(dict(error='Not found'),404)
            self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_POST(self):
            nonlocal detector
            try:
                host=self.headers.get('Host','');origin=self.headers.get('Origin')
                if host.split(':')[0] not in {'localhost','127.0.0.1'} or (origin and origin!='http://'+host):return self.reply(dict(error='Local same-origin only'),403)
                if self.path!='/api/detect':return self.reply(dict(error='Not found'),404)
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=28*1024*1024:return self.reply(dict(error='Upload too large'),413)
                payload=json.loads(self.rfile.read(length));raw=base64.b64decode(payload['image_base64'].split(',')[-1],validate=True)
                with Image.open(BytesIO(raw)) as im:im.verify()
                upload=runtime/'uploads'/f'{uuid.uuid4().hex}.image';upload.parent.mkdir(exist_ok=True);upload.write_bytes(raw)
                with lock:
                    if detector is None:detector=load_detector(read(Path(config['source_group_root'])/'detection_summary.json')['model'])
                    detection=run_detection(upload,runtime/'runs',detector=detector,device='cpu')
                    request=dict(model_directory=str(model_dir),tasks=[dict(image=str(upload),records=detection['records'])])
                    proc=subprocess.run([str(find_onnx_python()),'-m','vision.auto_identity.pilot_worker'],input=json.dumps(request),text=True,capture_output=True,encoding='utf-8',cwd=PROJECT,timeout=180,env=dict(os.environ,PYTHONIOENCODING='utf-8'))
                    if proc.returncode:raise RuntimeError(proc.stderr[-1200:])
                    identities=json.loads(proc.stdout);rows=[];folder=Path(detection['directory'])
                    for raw,pred in zip(detection['records'],identities['tasks'][0]['records']):
                        assert raw['id']==pred['id']
                        item=dict(pred,number=raw['number'],crop_url=url(folder/raw['crop']))
                        if candidate_score_threshold is not None and (not item['accepted']) and item.get('candidate_name') and float(item['score']) >= candidate_score_threshold:
                            item['accepted']=True;item['hero_id']=None;item['hero_name']=item['candidate_name']
                            item['reason']='candidate_display_threshold';item['identity_status']='candidate_identity';item['is_ground_truth']=False
                        if score_threshold is not None and (not item['accepted'] or float(item['score']) < score_threshold):
                            item['accepted']=False;item['hero_id']=None;item['hero_name']='unknown'
                            item['reason']='inference_score_calibration_reject'
                        rows.append(item)
                    preview(folder,rows);write_json(folder/'identities.json',identities)
                    result=dict(count=len(rows),accepted=sum(r['accepted'] for r in rows),records=rows,preview=url(folder/'identity_preview.jpg'),run_id=detection['run_id'])
                    write_json(folder/'demo_result.json',result)
                return self.reply(result)
            except Exception as e:return self.reply(dict(error=f'{type(e).__name__}: {e}'),400)
    return Handler

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-directory',type=Path,required=True);p.add_argument('--report',type=Path,action='append',default=[]);p.add_argument('--port',type=int,default=8769);p.add_argument('--score-threshold',type=float,default=None);p.add_argument('--candidate-score-threshold',type=float,default=None)
    a=p.parse_args();server=ThreadingHTTPServer(('127.0.0.1',a.port),handler(a.model_directory.resolve(),[r.resolve() for r in a.report],a.score_threshold,a.candidate_score_threshold));server.daemon_threads=True
    print(f'Optimized identity demo http://127.0.0.1:{a.port}',flush=True);server.serve_forever()
