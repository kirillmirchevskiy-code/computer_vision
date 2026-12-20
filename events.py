import json
from itertools import product
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d, median_filter, maximum_filter1d
from coach_hw.contract import load_input, out_path, save_strokes
from coach_hw.data import load_strokes_train, load_split
from coach_hw.metrics import event_prf
from people import smooth

def norm(a):
    return np.linalg.norm(a,axis=-1)

def motion(k):
    hip = k[:,11:13,:2].mean(1)
    shoulder = k[:,5:7,:2].mean(1)
    size = norm(shoulder-hip)
    typical = max(10, np.median(size[size>10]) if np.any(size>10) else 10)
    scale = median_filter(size,size=15).clip(.63*typical,1.5*typical)
    ok = (size>.32*typical) & (k[:,[5,6,11,12],2].mean(1)>.25)
    cuts = (~ok) | (norm(np.diff(hip,axis=0,prepend=hip[:1]))>.75*scale)
    bad = maximum_filter1d(cuts.astype(int),size=7).astype(bool)
    rel = k[:,[10,9],:2] - hip[:,None,:]
    speed = norm(np.gradient(rel,axis=0))/scale[:,None]
    valid = k[:,[10,9],2]>.23
    speed[~valid] = 0
    speed[bad] = 0
    return speed, scale, bad

def basic(k):
    v = norm(np.gradient(k[:,10,:2],axis=0))
    return find_peaks(v,height=18,distance=18)[0]

def signal(k, left=.35):
    speed, scale, bad = motion(k)
    right, other = speed.T
    # Вторая кисть информативна на двуручных ударах, но при подбросе даёт отдельный пик.
    v = np.maximum(right, left*other)
    v = gaussian_filter1d(np.minimum(v,1.1),1.25)
    v[bad] = 0
    return v

def contacts(v, factor, gap, shift):
    ref = np.percentile(v,98)
    height = np.clip(factor*ref,.085,.31)
    peaks = find_peaks(v, height=height, prominence=.48*height, distance=gap)[0]
    return [int(i+shift) for i in peaks if 2 <= i+shift < len(v)-1]

def train_search():
    gt = load_strokes_train()
    poses = {c:smooth(load_input('poses',c,True)) for c in gt if c!='player_4'}
    trials = []
    for left in [0,.45,.8]:
        signals = {c:signal(k,left) for c,k in poses.items()}
        for factor,gap,shift in product([.50,.6,.7,.8,.9,1.0],[20,30,40,50],[-3,-2,-1,0,1,2]):
            pairs = [(contacts(v,factor,gap,shift),[s['contact'] for s in gt[c]]) for c,v in signals.items()]
            p = [i*10000+v for i,(pred,_) in enumerate(pairs) for v in pred]
            g = [i*10000+v for i,(_,truth) in enumerate(pairs) for v in truth]
            trials.append(dict(left=left,factor=factor,gap=gap,shift=shift,**event_prf(p,g,tol=3)))
    table = pd.DataFrame(trials).sort_values('f1',ascending=False,kind='stable')
    table.to_csv(out_path(4,'train_search.csv'),index=False)
    return table

def params():
    row = pd.read_csv(out_path(4,'train_search.csv')).iloc[0]
    return dict(left=float(row.left),factor=float(row.factor),gap=int(row.gap),shift=int(row['shift']))

def find_strokes(k, config):
    v = signal(k,config['left'])
    return contacts(v,config['factor'],config['gap'],config['shift'])

def find_phases(v,c,prev_c,next_c):
    # Начало разгона определяю по пересечению 40% локального максимума.
    lower = max(0,c-30,(prev_c+c)//2+1 if prev_c is not None else 0)
    upper = min(len(v)-1,c+30,(c+next_c)//2 if next_c is not None else len(v)-1)
    peak = np.max(v[c-2:c+4])
    b = c-1
    while b>max(lower+1,c-14) and v[b]>.4*peak:
        b-=1
    begin = max(lower,b-16)
    a = begin + int(np.argmin(v[begin:max(begin+1,b-2)]))
    end = min(c+4,upper)
    while end<upper and v[end]>.22*peak:
        end+=1
    return dict(start=a,backswing_end=b,contact=c,end=end)

def events_for_clip(clip, config):
    k = load_input('poses',clip)
    raw = load_input('poses',clip,variant='rtm_raw')
    save_strokes(clip,[{'contact':i} for i in basic(k)],'v1')
    save_strokes(clip,[{'contact':i} for i in find_strokes(raw,config)],'raw')
    peaks = find_strokes(k,config)
    v = signal(k,config['left'])
    phases = [find_phases(v,c,p,n) for p,c,n in zip([None]+peaks,peaks,peaks[1:]+[None])]
    save_strokes(clip,phases)
    return phases

if __name__ == '__main__':
    print(train_search().head(8).to_string(index=False))
