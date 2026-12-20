from pathlib import Path
import cv2, json, numpy as np
from people import ROOT, WEIGHTS, device, batches
from coach_hw.data import load_strokes_train, load_split, iter_frames, clip_info
from coach_hw.contract import load_input
from ultralytics import YOLO

def proposals():
    folder = ROOT/'prep'
    folder.mkdir(exist_ok=True)
    model = YOLO(WEIGHTS / 'yolo11m-seg.pt')
    for clip, strokes in load_strokes_train().items():
        selected_clips = {p.stem.rsplit('_',1)[0] for p in (ROOT/'output/L3/annotations/labels').glob('*.txt')}
        if selected_clips and clip not in selected_clips:
            continue
        assert clip in load_split()['train']
        if (folder/f'{clip}.json').exists():
            continue
        targets = {s['contact']+dt for s in strokes for dt in [-10,-5,-2,0,2,6]}
        photos, names, data = [], [], {}
        for t, frame in iter_frames(clip):
            if t not in targets:
                continue
            names.append(f'{clip}_{t:05}')
            photos.append(frame)
        for i in range(0,len(photos),6):
            results = model.predict(photos[i:i+6], classes=[32,38], conf=.025,
                                    iou=.5, imgsz=1088, device=device(), verbose=False)
            for name, result in zip(names[i:i+6], results):
                data[name] = result.boxes.data.cpu().numpy().round(4).tolist()
        (folder/f'{clip}.json').write_text(json.dumps(data))
        print(clip,len(data),flush=True)

if __name__ == '__main__':
    proposals()
