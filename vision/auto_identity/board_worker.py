"""Standalone ONNX worker. Uses an existing ONNX Python, without modifying environments.

Preprocessing follows TFT Copilot's RGB + Gaussian anchor protocol.
Required Notice: Copyright TFT Copilot contributors
PolyForm Noncommercial 1.0.0; see THIRD_PARTY_NOTICES.md.
"""
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image


def run(request):
    started = time.perf_counter()
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 4
    settings.inter_op_num_threads = 1
    session = ort.InferenceSession(request['weights'], sess_options=settings, providers=['CPUExecutionProvider'])
    meta = json.loads(Path(request['meta']).read_text(encoding='utf-8'))['identity']
    if meta.get('in_ch') != 4 or session.get_inputs()[0].shape[1] != 4:
        raise ValueError('Expected the 4-channel context + anchor identity model')
    with Image.open(request['image']) as opened:
        image = opened.convert('RGB')
    mean = np.array(meta['mean'], np.float32)[:, None, None]
    std = np.array(meta['std'], np.float32)[:, None, None]
    tasks, arrays = [], []
    for record in request['records']:
        x1, y1, x2, y2 = record['xyxy']
        # Identity model sees surrounding context, not a stretched YOLO bounding box.
        # Body height normalizes the mobile-to-PC scale; this remains experimental.
        scale = float(np.clip((y2 - y1) / 125., .60, 1.8))
        ax, ay = (x1 + x2) / 2., y2 - .025 * (y2 - y1)
        variants = []
        for delta in (-.045, 0., .045):
            cx, cy = ax + delta * (x2 - x1), ay
            width, height = max(1, round(180 * scale)), max(1, round(205 * scale))
            left, top = round(cx - 90 * scale), round(cy - 165 * scale)
            rgb = np.asarray(image.crop((left, top, left + width, top + height)), np.float32) / 255.
            yy, xx = np.mgrid[:height, :width]
            anchor = np.exp(-((xx - (cx - left)) ** 2 + (yy - (cy - top)) ** 2) / (200 * scale ** 2)).astype(np.float32)
            tensor = np.concatenate([rgb.transpose(2, 0, 1), anchor[None]], axis=0)
            h, w = meta['size']
            tensor = cv2.resize(tensor.transpose(1, 2, 0), (w, h), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
            tensor[:3] = (tensor[:3] - mean) / std
            arrays.append(tensor.astype(np.float32))
            variants.append(dict(context_xyxy=[left, top, left + width, top + height], anchor_xy=[cx, cy]))
        tasks.append(dict(id=record['id'], variants=variants))
    predictions = []
    if arrays:
        for start in range(0, len(arrays), 12):
            batch = np.stack(arrays[start:start + 12])
            logits = session.run(None, {session.get_inputs()[0].name: batch})[0]
            values = np.exp(logits - logits.max(axis=-1, keepdims=True))
            predictions.extend(values / values.sum(axis=-1, keepdims=True))
    for number, task in enumerate(tasks):
        for offset, variant in enumerate(task['variants']):
            probabilities = predictions[number * 3 + offset]
            order = np.argsort(probabilities)[::-1][:3]
            variant['top3'] = [dict(api_name=meta['classes'][int(i)], score=float(probabilities[i])) for i in order]
    return dict(records=tasks, elapsed_seconds=time.perf_counter() - started, provider='CPUExecutionProvider',
                confidence_semantics='uncalibrated_softmax_not_probability_of_correctness')


if __name__ == '__main__':
    request = json.load(sys.stdin)
    json.dump(run(request), sys.stdout, ensure_ascii=True)
