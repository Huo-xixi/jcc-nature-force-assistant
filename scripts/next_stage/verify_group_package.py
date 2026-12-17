"""Verify completeness, provenance, pixel crops, and untouched originals for review delivery."""
from collections import Counter
from pathlib import Path
import json
from PIL import Image,ImageOps
import numpy as np

from vision.piece_pipeline.common import PROJECT,sha256,write_json

root=PROJECT/'artifacts/identity_groups_20261117'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
data=read(root/'review_data.json');inv=read(root/'inventory.json');all_crops=read(root/'crops.json')
errors=[]
ids=[c for g in data['groups'] for c in g['members']]
if len(ids)!=len(set(ids)) or set(ids)!=set(data['records']):errors.append('Groups do not partition representatives')
occurrences=[c for r in data['records'].values() for c in r['occurrence_ids']]
if len(occurrences)!=len(set(occurrences)) or set(occurrences)!={r['id'] for r in all_crops}:errors.append('Occurrence coverage mismatch')
for r in data['records'].values():
 if 'capture1' in r['capture_groups'] and not r['protected_development']:errors.append('Lost capture1 isolation')
 if sha256(root/r['crop'])!=r['crop_sha256']:errors.append('Changed crop '+r['id'])
source_changes=[]
for row in inv['images']:
 if sha256(row['path'])!=row['sha256']:source_changes.append(row['path'])
if source_changes:errors.append('Source image hashes changed')
# Deterministic stratified pixel checks include all seven collections.
checked=[]
for capture in [f'capture{i}' for i in range(1,8)]:
 choices=[r for r in all_crops if capture in r['capture_groups']]
 for r in choices[::max(1,len(choices)//8)][:8]:
  with Image.open(r['source_path']) as im:
   expected=np.asarray(ImageOps.exif_transpose(im).convert('RGB').crop(r['xyxy']))
  with Image.open(root/r['crop']) as im:actual=np.asarray(im.convert('RGB'))
  if not np.array_equal(expected,actual):errors.append('Pixel crop differs '+r['id'])
  checked.append(r['id'])
fingerprints=read(PROJECT/'artifacts/next_stage_20261115/audit/original_fingerprints.json')
historical_changes=[]
for file,digest in fingerprints.items():
 path=Path(file)
 if not path.exists() or sha256(path)!=digest:historical_changes.append(file)
# Report preexisting discrepancies explicitly, without overwriting historical data.
if historical_changes:errors.append('Historical fingerprint discrepancies require investigation')
model_info=read(root/'feature_model_provenance.json')
if sha256(model_info['source'])!=model_info['source_sha256']:errors.append('Original identity model changed')
report=dict(passed=not errors,errors=errors,unique_sources_checked=len(inv['images']),
 original_sources_unchanged=not source_changes,historical_files_checked=len(fingerprints),
 historical_discrepancies=historical_changes,representative_crops_hash_checked=len(data['records']),
 crop_pixels_checked=len(checked),crop_pixel_test_ids=checked,all_seven_captures=inv['all_seven_present'],
 raw_frame_counts=inv['per_capture'],previous_audit_missing=len(inv['missing_from_previous_audit']),
 groups=len(data['groups']),grouping_is_ground_truth=False,real_identity_accuracy_measured=False,
 reviews_created=False)
write_json(root/'verification.json',report)
print(json.dumps(report,ensure_ascii=True))
if errors:raise SystemExit(1)
