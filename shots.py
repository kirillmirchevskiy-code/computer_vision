import copy
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit
from coach_hw.data import STROKE_TYPES, load_thetis, load_strokes_train, load_strokes, load_split
from coach_hw.contract import load_input, out_path, save_stroke_types
from coach_hw.metrics import stroke_cls_report
from people import smooth
from events import norm, signal

def window(k, t, radius=18):
    ids = np.clip(np.arange(t-radius,t+radius+1),0,len(k)-1)
    xy = k[ids,:,:2].copy()
    ok = k[ids,:,2]>.18
    for j in range(5,17):
        good = np.flatnonzero(ok[:,j])
        if len(good) and len(good)<len(ids):
            for d in [0,1]:
                xy[:,j,d] = np.interp(np.arange(len(ids)),good,xy[good,j,d])
    hip = xy[:,11:13].mean(1)
    scale = np.median(norm(xy[:,5:7].mean(1)-hip))
    return np.clip((xy-hip[:,None])/max(10,scale),-4,4)

def features(xy, invariant):
    if not invariant:
        return xy[:,:,5:].reshape(len(xy),xy.shape[1],-1)
    # Высоты и расстояния не меняются при отражении кадра слева направо.
    pairs = [(9,10),(5,6),(7,8),(9,6),(10,5),(9,5),(10,6),(9,11),(10,12),
             (7,11),(8,12),(5,12),(6,11),(15,16),(13,14),(7,10),(8,9)]
    dist = np.stack([norm(xy[:,:,a]-xy[:,:,b]) for a,b in pairs],axis=2)
    velocity = norm(np.gradient(xy[:,:,[7,8,9,10]],axis=1))
    return np.concatenate([xy[:,:,5:,1],dist,velocity*3],axis=2)

def thetis_windows():
    th = load_thetis()
    xs,ys,groups = [],[],[]
    clips = np.split(th['kps'],np.cumsum(th['lengths'])[:-1])
    for k,label,person in zip(clips,th['labels'],th['subjects']):
        if label not in STROKE_TYPES:
            continue
        pose = smooth(k)
        v = signal(pose,.6)
        center = len(v)//2
        w = np.exp(-.5*((np.arange(len(v))-center)/(.3*len(v)))**2)
        t = int((v*w).argmax()) if v.any() else center
        xs.append(window(pose,t))
        ys.append(STROKE_TYPES.index(label))
        groups.append(person)
    return np.stack(xs),np.array(ys),np.array(groups)

def side_windows():
    xs,ys = [],[]
    for clip, strokes in load_strokes_train().items():
        assert clip in load_split()['train']
        k = smooth(load_input('poses',clip,True))
        for s in strokes:
            if s['type'] in STROKE_TYPES:
                xs.append(window(k,s['contact']))
                ys.append(STROKE_TYPES.index(s['type']))
    return np.stack(xs), np.array(ys)

class ShotNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n,48,5,padding=2),nn.BatchNorm1d(48),nn.ReLU(),
            nn.Conv1d(48,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(2),
            nn.Conv1d(64,64,3,padding=1),nn.BatchNorm1d(64),nn.ReLU(),
            nn.AdaptiveAvgPool1d(3),nn.Flatten(),nn.Dropout(.3),nn.Linear(192,3))

    def forward(self,x):
        return self.net(x.transpose(1,2))

def train_epoch(model,optimizer,x,y,adapt=False):
    model.train()
    w = (len(y)/torch.bincount(y).float()).sqrt()
    loss_fn = nn.CrossEntropyLoss(weight=w,label_smoothing=.04)
    for ids in torch.randperm(len(x)).split(32 if adapt else 64):
        sample = x[ids].roll(int(torch.randint(-2,3,(1,))),dims=1)
        sample = sample + .02*torch.randn_like(sample)
        optimizer.zero_grad()
        loss = loss_fn(model(sample),y[ids])
        loss.backward()
        optimizer.step()

def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)

@torch.no_grad()
def predict(net,x):
    net.eval()
    return net(tensor(x)).softmax(1).numpy()

def evaluate(net,x,y):
    types = np.array(STROKE_TYPES)
    result = stroke_cls_report(types[predict(net,x).argmax(1)],types[y])
    return result['accuracy'],result['macro_f1']

def fit_types():
    start = time.perf_counter()
    torch.set_num_threads(2)
    X,Y,groups = thetis_windows()
    side,labels = side_windows()
    train,val = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,Y,groups))
    assert not set(groups[train]) & set(groups[val])
    info = {'train_players':sorted(set(groups[train])),'val_players':sorted(set(groups[val])),
            'train':len(train),'val':len(val),'side':len(side)}
    out_path(5,'split.json').write_text(json.dumps(info,indent=1))
    history = []
    for invariant,initial,adapted in [(False,'v1','side'),(True,'dist','final')]:
        torch.manual_seed(32)
        x = tensor(features(X,invariant))
        xs = tensor(features(side,invariant))
        y,ys = torch.tensor(Y),torch.tensor(labels)
        net = ShotNet(x.shape[-1])
        optimizer = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.005)
        best = -1
        for epoch in range(1,17):
            train_epoch(net,optimizer,x[train],y[train])
            acc,f1 = evaluate(net,x[val],Y[val])
            history.append([initial,epoch,acc,f1])
            if f1>best:
                best = f1
                state = copy.deepcopy(net.state_dict())
        net.load_state_dict(state)
        torch.save(state,out_path(5,initial+'.pt'))
        print(initial,round(best,4),flush=True)
        optimizer = torch.optim.AdamW(net.parameters(),lr=.0008)
        for epoch in range(1,16):
            train_epoch(net,optimizer,xs,ys,True)
        torch.save(net.state_dict(),out_path(5,adapted+'.pt'))
        history.append([adapted,15,*evaluate(net,x[val],Y[val])])
    hist = pd.DataFrame(history,columns=['variant','epoch','accuracy','macro_f1'])
    hist.to_csv(out_path(5,'validation.csv'),index=False)
    out_path(5,'runtime.txt').write_text(str(time.perf_counter()-start))
    return hist

def classify_batch(windows,tag='final'):
    x = features(np.stack(windows),tag in ['dist','final'])
    model = ShotNet(x.shape[-1])
    model.load_state_dict(torch.load(out_path(5,tag+'.pt'),map_location='cpu',weights_only=True))
    return predict(model,x)

def evaluate_types():
    gt = load_strokes()
    clips = load_split()['test']
    poses = {c:load_input('poses',c) for c in clips}
    for tag in ['v1','dist','side','final','pipeline']:
        if tag=='pipeline':
            queries = [(c,s['contact']) for c in clips for s in load_input('strokes',c)]
        else:
            queries = [(c,s['contact']) for c in clips for s in gt[c] if s['type'] in STROKE_TYPES]
        wins = [window(poses[c],t) for c,t in queries]
        scores = classify_batch(wins,'final' if tag=='pipeline' else tag)
        pred = {c:{} for c in clips}
        for (c,t),proba in zip(queries,scores):
            pred[c][t] = STROKE_TYPES[int(proba.argmax())]
        if tag=='pipeline':
            out_path(5,'pipeline.json').write_text(json.dumps(pred,indent=1))
        else:
            save_stroke_types(pred,'' if tag=='final' else tag)
            if tag=='final':
                pd.DataFrame([(c,t,*p) for (c,t),p in zip(queries,scores)],
                             columns=['clip','frame',*STROKE_TYPES]).to_csv(out_path(5,'scores.csv'),index=False)

if __name__ == '__main__':
    fit_types()
