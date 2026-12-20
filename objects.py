from pathlib import Path
import cv2, json, shutil, time
import pandas as pd
import yaml
from coach_hw.data import DATA, ROOT, load_split, iter_frames
from coach_hw.contract import save_detections, out_path, save_train_frames
from people import device, WEIGHTS

def make_dataset():
    from ultralytics import YOLO
    base = YOLO(WEIGHTS/'yolo11s.pt')
    folder = ROOT/'train_data'
    ann = out_path(3,'annotations')/'labels'
    files = sorted(ann.glob('*.txt'))
    split = load_split()
    counts = []
    for c in sorted({p.stem.rsplit('_',1)[0] for p in files}):
        assert c in split['train'] and c not in split['test']
        targets = {int(p.stem.rsplit('_',1)[1]):p for p in files if p.stem.rsplit('_',1)[0]==c}
        part = 'val' if c=='osaka_3' else 'train'
        for kind in ['images','labels']:
            (folder/kind/part).mkdir(exist_ok=True,parents=True)
        for t,fr in iter_frames(c):
            if t not in targets:
                continue
            p = targets[t]
            image = folder/'images'/part/(p.stem+'.jpg')
            assert cv2.imwrite(str(image),fr,[cv2.IMWRITE_JPEG_QUALITY,96])
            # Сохраняю исходную голову COCO, меняю только номера двух классов.
            txt = ''.join(('38' if r[0]=='0' else '32')+r[1:]+'\n' for r in p.read_text().splitlines())
            (folder/'labels'/part/p.name).write_text(txt)
            counts.append((p.stem,c,part,txt.count('\n')))
    assert len(files)==len(counts) and len(files)>=150
    save_train_frames([p.stem for p in files])
    manifest = pd.DataFrame(counts,columns=['frame','clip','split','boxes'])
    manifest.to_csv(out_path(3,'split.csv'),index=False)
    spec = dict(path=str(folder),train='images/train',val='images/val',names=base.names)
    path = folder/'tennis.yaml'
    path.write_text(yaml.safe_dump(spec))
    return path

def fit_detector(config):
    from ultralytics import YOLO
    model = YOLO(WEIGHTS/'yolo11s.pt')
    model.train(data=str(config), epochs=8, batch=4, imgsz=640, device=device(), workers=0,
                optimizer='SGD',lr0=.0025,lrf=.2,momentum=.9,weight_decay=.0005,nbs=16,
                warmup_epochs=1.,warmup_bias_lr=.005,freeze=10,mosaic=.15,close_mosaic=2,
                fliplr=.5,scale=.24,translate=.07,seed=12,amp=False,plots=False,cache=False,
                project=str(ROOT/'runs'),name='tennis',exist_ok=True,verbose=False)
    shutil.copyfile(model.trainer.save_dir/'results.csv',out_path(3,'training.csv'))
    shutil.copyfile(model.trainer.last, out_path(3,'tennis.pt'))

def detect_objects(model, images, threshold=.001):
    result = model.predict(images,conf=threshold, iou=.55, classes=[38,32],
                           imgsz=960,device=device(),max_det=40,verbose=False)
    return [[[float(x),float(y),float(r),float(b),int(cls==32),float(p)]
             for x,y,r,b,p,cls in res.boxes.data.cpu().numpy()] for res in result]

def predict_objects():
    from ultralytics import YOLO
    files = sorted((DATA/'objects_test'/'images').glob('*.jpg'))
    for tag,weight in [('base',WEIGHTS/'yolo11s.pt'), ('finetuned',out_path(3,'tennis.pt'))]:
        model = YOLO(weight)
        pred = {}
        for i in range(0,len(files),4):
            chunk = files[i:i+4]
            boxes = detect_objects(model,[cv2.imread(str(p)) for p in chunk])
            pred.update({p.name:b for p,b in zip(chunk,boxes)})
        save_detections(pred,tag)

if __name__ == '__main__':
    ts = time.perf_counter()
    config = make_dataset()
    fit_detector(config)
    predict_objects()
    out_path(3,'runtime.txt').write_text(str(time.perf_counter()-ts))
