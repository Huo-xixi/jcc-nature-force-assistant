"""Exercise persistent inference on real archived frames; no accuracy claim."""
import json
import time
from pathlib import Path
from PIL import Image
from vision.live.core import Engine, PROJECT

root=PROJECT/'artifacts/mumu_live_20261202'
profile=json.loads((PROJECT/'vision/live/profile.json').read_text(encoding='utf-8'))
source=PROJECT/'artifacts/capture11_direct_20261124_v4/runs/20261124T090505Z_c64a7706/source.png'
started=time.perf_counter();engine=Engine();load=time.perf_counter()-started
results=[]
with Image.open(source) as im:
    for i in range(3):
        result=engine.process(im.convert('RGB'),profile,root/'offline_frame.png')
        results.append(result)
        print(json.dumps(dict(frame=i,seconds=result['inference_seconds'],champions=result['champions'],items=result['items']),ensure_ascii=True),flush=True)
report=dict(source=str(source),model_load_seconds=load,results=results,
            validation='Archived training-match frame repeated three times: integration/timing only, not independent accuracy or motion validation')
(root/'offline_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
