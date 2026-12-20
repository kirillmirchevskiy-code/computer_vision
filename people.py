from pathlib import Path
import time
import numpy as np
import pandas as pd
import cv2
from scipy.optimize import linear_sum_assignment
from coach_hw.data import ROOT, clip_info, iter_frames, load_split
from coach_hw.contract import load_input, out_path, save_player, save_poses

BOX = ['x1','y1','x2','y2']
WEIGHTS = ROOT / 'weights'

def device():
    import torch
    if torch.cuda.is_available():
        return 'cuda:0'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'

def batches(clip, size=16):
    batch = []
    for i, frame in iter_frames(clip):
        batch.append(frame)
        if len(batch) == size:
            yield i + 1 - len(batch), batch
            batch = []
    if batch:
        yield i + 1 - len(batch), batch

def ious(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.maximum(0, rb-lt).prod(2)
    area = lambda x: (x[:,2:4] - x[:,:2]).prod(1)
    return inter / np.maximum(1, area(a)[:,None] + area(b)[None,:] - inter)

def track_people(clip, model):
    live, rows, last_id = {}, [], 0
    for start, frames in batches(clip):
        result = model.predict(frames, imgsz=576, device=device(), conf=.21,
                               iou=.55, rect=True, verbose=False, max_det=20)
        for t, res in enumerate(result, start):
            live = {k:v for k,v in live.items() if t-v[0] <= 9}
            boxes = res.boxes.data.cpu().numpy()[:, :5]
            if not len(boxes):
                continue
            pose = res.keypoints.data.cpu().numpy()
            ids = {}
            if live:
                keys = list(live)
                prev = np.stack([live[k][1] for k in keys])
                overlap = ious(prev, boxes)
                for i,j in zip(*linear_sum_assignment(1-overlap)):
                    if overlap[i,j] >= .22:
                        ids[j] = keys[i]
            for j, b in enumerate(boxes):
                if j not in ids:
                    last_id += 1
                    ids[j] = last_id
                key = ids[j]
                live[key] = (t, b)
                rows.append([t, key, *b, *pose[j].ravel()])
    cols = ['frame','track_id', *BOX, 'score'] + [f'p{i}' for i in range(51)]
    return pd.DataFrame(rows, columns=cols)

def track_file(clip):
    return out_path(1, 'tracks') / (clip+'.npz')

def run_tracks(clips, overwrite=False):
    from ultralytics import YOLO
    model = YOLO(WEIGHTS / 'yolo11n-pose.pt')
    for clip in clips:
        path = track_file(clip)
        if path.exists() and not overwrite:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        ts = time.perf_counter()
        df = track_people(clip, model)
        np.savez_compressed(path, rows=df.to_numpy('float32'), columns=np.asarray(df.columns,dtype='U16'),
                            seconds=time.perf_counter()-ts)
        print(clip, len(df), round(time.perf_counter()-ts,1), 's', flush=True)

def read_tracks(clip):
    with np.load(track_file(clip)) as f:
        return pd.DataFrame(f['rows'], columns=['frame','track_id', *BOX, 'score'] + [f'p{i}' for i in range(51)]).astype({'track_id':int,'frame':int})

if __name__ == '__main__':
    run_tracks(['osaka_1'] + load_split()['test'])

def select_player(tracks):
    d = tracks.copy()
    d['h'] = d.y2-d.y1
    d['cx'] = (d.x1 + d.x2)/2
    scale = d.groupby('frame').h.max().median()
    d = d[(d.h > .42*scale) & (d.h>80)].copy()
    # Движение рук относительно таза помогает отличать игрока от зрителей.
    k = d[[f'p{i}' for i in range(51)]].to_numpy().reshape(-1,17,3)
    wrists = k[:,9:11,:2] - k[:,11:13,:2].mean(1,keepdims=True)
    offsets = pd.DataFrame(wrists.reshape(-1,4),index=d.index)
    delta = offsets.groupby(d.track_id).diff().to_numpy().reshape(-1,2,2)
    d['motion'] = np.linalg.norm(delta,axis=2).max(1)/d.h
    g = d.groupby('track_id')
    strength = (g.motion.transform(lambda x:x.quantile(.85)).fillna(0)/.055).clip(0,1)
    duration = (g.frame.transform('size')/60).clip(0,1)
    d['value'] = (1.35*strength*duration + .7*duration + .9*d.score
                  + .95*(d.h/scale).clip(0,1.3) - 1.15*abs(d.cx/640-1))
    # Лучший путь по всему клипу. У пропуска есть своя цена, можно переждать перекрытие.
    f = d.frame.to_numpy()
    idx = np.split(np.arange(len(f)), np.flatnonzero(np.diff(f))+1)
    arr = d[[*BOX,'track_id','value']].to_numpy()
    best, back = np.zeros(1), []
    for n, rows in enumerate(idx):
        cur = arr[rows]
        costs = np.zeros((len(best), len(rows)+1))
        if n:
            prev = arr[idx[n-1]]
            same = prev[:,None,4] == cur[None,:,4]
            costs[:-1,:-1] = 4*same + 2.2*ious(prev,cur) - 4
            costs[-1,-1] = 1.9
        scores = best[:,None] + costs
        back.append(scores.argmax(0))
        best = scores.max(0) + np.r_[cur[:,5], 1.45]
    j, chosen = best.argmax(), []
    for rows, parents in reversed(list(zip(idx,back))):
        if j != len(rows):
            chosen.append(rows[j])
        j = parents[j]
    path = d.iloc[chosen[::-1]].copy()
    # Нельзя склеивать два куска через чужой ID, пока исходный трек непрерывен.
    for key, part in path.groupby('track_id'):
        a,b = part.frame.min(),part.frame.max()
        if len(part)==b-a+1:
            continue
        track = tracks[(tracks.track_id==key) & tracks.frame.between(a,b)]
        if len(track)==b-a+1:
            path = pd.concat([path[~path.frame.between(a,b)],track]).sort_values('frame')
    return path

def fill_gaps(selected):
    box = selected.set_index('frame')[BOX]
    out = box.reindex(range(box.index.min(),box.index.max()+1))
    for a,b in zip(box.index[:-1],box.index[1:]):
        if 1 < b-a <= 7 and ious(box.loc[[a]].values,box.loc[[b]].values)[0,0]>.25:
            out.loc[a:b] = np.linspace(box.loc[a],box.loc[b],b-a+1)
    return out.dropna().reset_index()

def player_and_yolo(clip):
    selected = select_player(read_tracks(clip))
    boxes = fill_gaps(selected)
    save_player(clip,boxes)
    selected[['frame','track_id','score']].to_csv(out_path(1,clip+'_ids.csv'),index=False)
    k = np.zeros((clip_info(clip)['n_frames'],17,3),np.float32)
    k[selected.frame] = selected[[f'p{i}' for i in range(51)]].values.reshape(-1,17,3)
    save_poses(clip,k,'yolo_raw')
    save_poses(clip,smooth(k),'yolo_smooth')
    return boxes

def rtm_session(coreml=False):
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.log_severity_level = 3
    providers = [p for p in ['CUDAExecutionProvider','CPUExecutionProvider'] if p in ort.get_available_providers()]
    if coreml and 'CoreMLExecutionProvider' in ort.get_available_providers():
        opt.add_free_dimension_override_by_name('batch',8)
        providers = [('CoreMLExecutionProvider',{'ModelFormat':'MLProgram','MLComputeUnits':'ALL'}),'CPUExecutionProvider']
    return ort.InferenceSession(str(WEIGHTS/'rtmpose.onnx'), opt, providers=providers)

def estimate_rtm(clip, boxes, model):
    coords = boxes.set_index('frame')[BOX].to_dict('index')
    pose = np.zeros((clip_info(clip)['n_frames'],17,3),np.float32)
    mean = np.array([123.675,116.28,103.53],dtype='float32')
    std = np.array([58.395,57.12,57.375],dtype='float32')
    for start, frames in batches(clip, 8):
        batch, transforms, ids = [], [], []
        for t, frame in enumerate(frames,start):
            if t not in coords:
                continue
            x,y,r,b = [coords[t][k] for k in BOX]
            s = 1.25*max((r-x)/192,(b-y)/256)
            dx,dy = (r+x)/2-96*s,(y+b)/2-128*s
            M = np.float32([[s,0,dx],[0,s,dy]])
            crop = cv2.warpAffine(frame,M,(192,256),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            batch.append(((crop[:,:,::-1]-mean)/std).transpose(2,0,1))
            ids.append(t)
            transforms.append((s,dx,dy))
        if not batch:
            continue
        while len(batch)<8:
            batch.append(batch[-1])
        sx,sy = [a[:len(ids)] for a in model.run(None,{'input':np.stack(batch)})]
        s,dx,dy = np.float32(transforms).T[:,:,None]
        pose[ids,:,0] = sx.argmax(-1)*s/2+dx
        pose[ids,:,1] = sy.argmax(-1)*s/2+dy
        pose[ids,:,2] = np.clip(np.minimum(sx.max(-1),sy.max(-1)),0,1)
    return pose

def smooth(k):
    # Симметричное окно, чтобы не сдвигать контакт во времени.
    xy, conf = k[:,:,:2], k[:,:,2:]
    hip = xy[:,11:13].mean(1)
    scale = np.linalg.norm(hip-xy[:,5:7].mean(1),axis=1).clip(20)
    sums, weights = np.zeros_like(xy), np.zeros_like(conf)
    for lag, w in zip(range(-2,3),[1,3,5,3,1]):
        j = (np.arange(len(k))+lag).clip(0,len(k)-1)
        nearby = np.linalg.norm(hip[j]-hip,axis=1)<.75*scale
        wt = w*conf[j]**2*nearby[:,None,None]
        sums += wt*xy[j]
        weights += wt
    out = k.copy()
    out[:,:,:2] = np.where(conf>0,sums/weights.clip(1e-8),xy)
    return out

def run_pose(clip,model):
    ts = time.perf_counter()
    boxes = player_and_yolo(clip)
    raw = estimate_rtm(clip,boxes,model)
    save_poses(clip,raw,'rtm_raw')
    result = smooth(raw)
    save_poses(clip,result,'rtm_smooth')
    save_poses(clip,result)
    dt = time.perf_counter()-ts
    out_path(2,clip+'_time.txt').write_text(str(dt))
    print(clip,len(boxes),len(raw),round(dt,1),flush=True)
