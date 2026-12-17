"""Replay existing NCC + SIFT/RANSAC shop recognition on video samples."""
from PIL import Image
from vision.auto_identity.catalog import OUTPUT, read
from vision.auto_identity.recognize import recognize_shop
from vision.auto_identity.video_demo import write
from vision.piece_pipeline.common import PROJECT
import time

root=PROJECT/'artifacts/video11_20261130'
data=read(root/'results.json');db=read(OUTPUT/'hero_database.json')
frames=[];start=time.perf_counter()
for i,frame in enumerate(data['frames']):
    with Image.open(root/'frames'/f"{frame['frame_index']:08}.jpg") as image:
        result=recognize_shop(image.convert('RGB'),db)
    frames.append(dict(time=frame['time'],frame_index=frame['frame_index'],**result))
    if (i+1)%20==0:print('Shop samples',i+1,flush=True)
rows=[r for f in frames for r in f['results']]
write(root/'shop_results.json',dict(algorithm='NCC color/edge diagnostics + SIFT ratio test + RANSAC geometric verification',
    summary=dict(samples=len(frames),slots=len(rows),accepted=sum(r['accepted'] for r in rows),seconds=time.perf_counter()-start,accuracy_verified=False),frames=frames))
print('Done',sum(r['accepted'] for r in rows),'/',len(rows),flush=True)
