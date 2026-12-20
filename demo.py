import json
import cv2
import numpy as np
from people import BOX, WEIGHTS, device, ious
from coach_hw.data import iter_frames
from coach_hw.contract import load_input, out_path
from objects import detect_objects

CLIP = 'sinner_1'
CONTACT = 307
FIRST, LAST = CONTACT-37, CONTACT+37
PHASES = ['start','backswing_end','contact','end']
NAMES = ['Подготовка','Конец замаха','Контакт','Завершение']
TYPES = {'forehand':'Форхенд','backhand':'Бэкхенд','serve':'Подача'}

def get_source():
    folder = out_path(6,'frames')
    folder.mkdir(exist_ok=True)
    for t,img in iter_frames(CLIP,FIRST,LAST+1):
        cv2.imwrite(str(folder/f'{t}.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,96])

def frame(t):
    return cv2.imread(str(out_path(6,'frames')/f'{t}.jpg'))

def segment():
    from ultralytics import YOLO
    model = YOLO(WEIGHTS/'yolo11m-seg.pt')
    boxes = load_input('player',CLIP).set_index('frame')[BOX]
    k = load_input('poses',CLIP)
    masks = np.zeros((LAST-FIRST+1,720,1280),dtype='uint8')
    log = []
    for t in range(FIRST,LAST+1):
        img = frame(t)
        x,y,r,b = box = boxes.loc[t].to_numpy()
        left = int(np.clip((x+r)/2-320,0,640))
        top = int(np.clip((y+b)/2-320,0,80))
        patch = img[top:top+640,left:left+640]
        pred = model.predict(patch,device=device(),classes=[0,38],imgsz=640,conf=.055,
                             retina_masks=True,verbose=False)[0]
        layer = masks[t-FIRST,top:top+640,left:left+640]
        person, racket = 0.,0.
        if pred.masks is not None:
            boxes_pred = pred.boxes.data.cpu().numpy()
            region = pred.masks.data.cpu().numpy()>.5
            for m,(x0,y0,x1,y1,p,cls) in zip(region,boxes_pred):
                rect = np.array([x0+left,y0+top,x1+left,y1+top])
                if cls==0 and ious(rect[None],box[None])[0,0]>.4 and person==0:
                    layer[m] = 1
                    person = float(p)
                if cls==38 and racket==0:
                    wrist = k[t,9:11,:2]
                    dist = np.linalg.norm(wrist-wrist.clip(rect[:2],rect[2:]),axis=1)
                    if dist.min()<.24*(b-y):
                        layer[m] = 2
                        racket = float(p)
        log.append({'frame':t,'player':person,'racket':racket})
    # Второй проход на целом кадре для смазанных и частично перекрытых объектов.
    for i,rec in enumerate(log):
        if rec['racket'] and rec['player']:
            continue
        t = rec['frame']
        f = frame(t)
        result = model.predict(f,device=device(),classes=[0,38],imgsz=1280,conf=.035,
                               retina_masks=True,verbose=False)[0]
        if result.masks is None:
            continue
        for mask,det in zip(result.masks.data.cpu().numpy(),result.boxes.data.cpu().numpy()):
            a,b,r,d,score,cls = det
            if cls==38 and not rec['racket']:
                wrist = k[t,9:11,:2]
                if np.linalg.norm(wrist-wrist.clip([a,b],[r,d]),axis=1).min() < 60:
                    masks[i][mask>.5] = 2
                    rec['racket'] = float(score)
            if cls==0 and not rec['player'] and ious(det[None,:4],boxes.loc[[t]].values)[0,0]>.4:
                masks[i][(mask>.5)&(masks[i]==0)] = 1
                rec['player'] = float(score)
    np.savez_compressed(out_path(1,'masks.npz'),labels=masks,first=FIRST,clip=CLIP)
    out_path(1,'mask_scores.json').write_text(json.dumps(log,indent=1))
    print('player',sum(bool(r['player']) for r in log),'racket',sum(bool(r['racket']) for r in log))
    print('no racket',[r['frame'] for r in log if not r['racket']])

def demo_boxes():
    from ultralytics import YOLO
    model = YOLO(out_path(3,'tennis.pt'))
    pred = {}
    for start in range(FIRST,LAST+1,4):
        ids = range(start,min(start+4,LAST+1))
        pred.update(zip(ids,detect_objects(model,[frame(i) for i in ids],.025)))
    out_path(3,'video_boxes.json').write_text(json.dumps(pred))

def angle(a,b,c):
    u,v = a-b,c-b
    return float(np.degrees(np.arccos(np.clip(u@v/max(np.linalg.norm(u)*np.linalg.norm(v),1e-8),-1,1))))

def measurements(k,t):
    p = k[t,:,:2]
    torso = p[5:7].mean(0)-p[11:13].mean(0)
    angles = {}
    for key,ids in [('elbow',[6,8,10]),('shoulder',[8,6,12]),('knee',[12,14,16])]:
        a,b,c = p[ids]
        value = angle(a,b,c)
        short = min(np.linalg.norm(a-b),np.linalg.norm(c-b))<.22*np.linalg.norm(torso)
        conf = float(k[t,ids,2].min())
        angles[key] = dict(deg=round(value,1),reliable=bool(conf>=.45 and not short),confidence=round(conf,3))
    conf = float(k[t,[5,6,11,12],2].min())
    tilt = np.degrees(np.arctan2(abs(torso[0]),-torso[1]))
    angles['tilt'] = dict(deg=round(float(tilt),1),reliable=bool(conf>=.45),confidence=round(conf,3))
    return angles

def wrist_speed(k):
    return np.linalg.norm(np.gradient(k[:,10,:2],axis=0),axis=1)*30

def make_passport():
    k = load_input('poses',CLIP)
    stroke = next(s for s in load_input('strokes',CLIP) if s['contact']==CONTACT)
    label = json.loads(out_path(5,'pipeline.json').read_text())[CLIP][str(CONTACT)]
    v = wrist_speed(k)
    peak = stroke['start']+int(v[stroke['start']:stroke['end']+1].argmax())
    phases = {name:dict(frame=t,angles=measurements(k,t),wrist_px_s=round(float(v[t]),1))
              for name,t in stroke.items()}
    result = dict(clip=CLIP, fps=30, type=label, side='right',phases=phases,
                  peak_wrist=dict(frame=peak,px_s=round(float(v[peak]),1)),
                  units='Углы в градусах в плоскости кадра. Наклон от вертикали. Скорость правой кисти в пикселях в секунду.',
                  reliability='Низкая уверенность при min(conf) < 0.45 или отрезке короче 0.22 торса. Даже надёжная точка не устраняет перспективное сокращение.')
    out_path(6,'passport.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__ == '__main__':
    get_source()
    segment()
    print(make_passport())
