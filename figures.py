import json
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from coach_hw.data import DATA, load_split,load_strokes,iter_frames
from coach_hw.contract import load_input,out_path
from coach_hw.viz import draw_pose
from coach_hw.metrics import load_yolo_labels, _iou
from events import signal,params,norm

def at(clip,t):
    return next(iter_frames(clip,int(t),int(t)+1))[1]

def show(ax,img,title):
    ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
    ax.set_title(title,fontsize=10)
    ax.axis('off')

def track_examples():
    clips = ['osaka_1']+load_split()['test']
    fig,axes = plt.subplots(4,3,figsize=(14,11),layout='constrained')
    for ax,c in zip(axes.flat,clips):
        df = load_input('player',c)
        t,x,y,r,b = map(int,df.iloc[len(df)//2])
        img = at(c,t)
        cv2.rectangle(img,(x,y),(r,b),(0,255,170),4)
        show(ax,img,f'{c} · {t}')
    axes.flat[-1].axis('off')
    plt.show()

def id_breaks(clip,t):
    ids = pd.read_csv(out_path(1,clip+'_ids.csv')).set_index('frame')
    df = load_input('player',clip).set_index('frame')
    fig,axes = plt.subplots(1,3,figsize=(14,3.2),layout='constrained')
    for ax,i in zip(axes,[t-1,t,t+1]):
        img = at(clip,i)
        if i in df.index:
            x,y,r,b = df.loc[i].astype(int)
            cv2.rectangle(img,(x,y),(r,b),(0,255,170),4)
        tag = str(int(ids.loc[i,'track_id'])) if i in ids.index else '—'
        show(ax,img,f'{clip} · кадр {i} · ID {tag}')
    plt.show()

def disagreements():
    peaks = []
    for c in load_split()['test']:
        a,b = [load_input('poses',c,variant=m+'_raw') for m in ['rtm','yolo']]
        length = norm(a[:,5:7,:2].mean(1)-a[:,11:13,:2].mean(1))
        ok = (a[:,5:,2]>.3)&(b[:,5:,2]>.3)
        difference = norm(a[:,5:,:2]-b[:,5:,:2])
        score = (difference*ok).sum(1)/ok.sum(1).clip(1)/length.clip(30)
        score[(ok.sum(1)<8)|(length<.6*np.median(length))]=0
        t = int(score.argmax())
        peaks.append((float(score[t]),c,t))
    return sorted(peaks,reverse=True)[:3]

def show_disagreements():
    fig,axes = plt.subplots(2,3,figsize=(13,8),layout='constrained')
    for j,(d,c,t) in enumerate(disagreements()):
        img = at(c,t)
        x,y,r,b = load_input('player',c).set_index('frame').loc[t].astype(int)
        for i,(tag,col) in enumerate([('yolo',(255,170,0)),('rtm',(40,240,240))]):
            k = load_input('poses',c,variant=tag+'_raw')
            pic = draw_pose(img.copy(),k[t],col,thickness=3)
            show(axes[i,j],pic[max(0,y-50):b+50,max(0,x-100):r+100],
                 f'{tag.upper()}  ·  {c}, {t}  ·  {d:.2f} торса')
    plt.show()

def plot_events(c):
    k = load_input('poses',c)
    raw = load_input('poses',c,variant='rtm_raw')
    v = signal(k,params()['left'])
    fig,axes = plt.subplots(2,1,figsize=(14,5.5),layout='constrained')
    for ax,arr,name,color in [(axes[0],raw,'До фильтра','#9a9ab8'),(axes[0],k,'После фильтра','#146c80')]:
        ax.plot(norm(np.gradient(arr[:,10,:2],axis=0))*30,lw=1.2,label=name,color=color)
    axes[0].set_ylabel('Правая кисть, пикс./с')
    axes[1].plot(v,label='Сигнал поиска',color='#146c80',lw=1.6)
    for name,color,marker,rows in [('Разметка','#c34d30','|',load_strokes()[c]),
                                   ('Прогноз','#27235e','o',load_input('strokes',c))]:
        idx = [s['contact'] for s in rows]
        axes[1].scatter(idx,v[idx],c=color,label=name,marker=marker,s=200 if marker=='|' else 26,zorder=3)
    axes[1].set(xlabel='Кадр',ylabel='Длин торса за кадр')
    for ax in axes:
        ax.grid(alpha=.15)
        ax.set_xlim(0,len(v))
        ax.legend(ncol=3,loc='upper right',fontsize=9)
    fig.suptitle(c)
    plt.show()

def error_shots(ids):
    c = 'player_3'
    k = load_input('poses',c)
    gt = {s['contact']:s for s in load_strokes()[c]}
    pred = load_input('types',c)
    rows = []
    fig,axes = plt.subplots(len(ids),3,figsize=(12,3.5*len(ids)),layout='constrained')
    for i,t in enumerate(ids):
        box = load_input('player',c).set_index('frame')
        assert pred[t]!=gt[t]['type']
        for j,dt in enumerate([-5,0,5]):
            u = t+dt
            img = at(c,u)
            x,y,r,b = box.loc[u].astype(int)
            draw_pose(img,k[u],(70,235,255),.3,3)
            for joint,col in [(10,(105,70,255)),(9,(255,150,30))]:
                cv2.circle(img,tuple(k[u,joint,:2].astype(int)),8,col,-1)
            show(axes[i,j],img[max(0,y-36):b+36,max(0,x-155):r+155],
                 f'{c} · {u}'+(' · контакт' if not dt else ''))
        torso = norm(k[t,5:7,:2].mean(0)-k[t,11:13,:2].mean(0))
        rows.append([t,gt[t]['type'],pred[t],load_input('types',c,variant='side')[t],
                     k[t,9,2],k[t,10,2],norm(k[t,9,:2]-k[t,10,:2])/torso])
    plt.show()
    return pd.DataFrame(rows,columns=['Кадр','Эталон','Ответ','Только адаптация','P левой','P правой','Кисти, торсов']).round(3)

def object_cases():
    gt = load_yolo_labels(DATA/'objects_test')
    pred = json.loads(out_path(3,'pred_finetuned.json').read_text())
    cases = {}
    for file,objects in gt.items():
        for g in objects:
            dets = [b for b in pred[file] if b[4]==g[4] and b[5]>=.20]
            best = max((_iou(g,b) for b in dets),default=0)
            if best<.5:
                label = ('локализация' if best>.12 else 'пропуск')+(' мяча' if g[4] else ' ракетки')
                cases.setdefault(label,[]).append((file,g,best))
        for b in pred[file]:
            if b[5]>.4 and max((_iou(g,b) for g in objects if g[4]==b[4]),default=0)<.1:
                label = 'лишняя ракетка' if b[4]==0 else 'лишний мяч'
                cases.setdefault(label,[]).append((file,b,b[5]))
    return cases

def object_examples(cases):
    gt = load_yolo_labels(DATA/'objects_test')
    pred = json.loads(out_path(3,'pred_finetuned.json').read_text())
    fig,axes = plt.subplots(1,len(cases),figsize=(14,4.6),layout='constrained')
    for ax,(label,i) in zip(axes,cases):
        file,g,val = object_cases()[label][i]
        img = cv2.imread(str(DATA/'objects_test'/'images'/file))
        for boxes,color in [(gt[file],(70,245,80)),(pred[file],(210,60,255))]:
            for box in boxes:
                if len(box)==6 and box[-1]<.2:
                    continue
                x,y,r,b = map(round,box[:4])
                cv2.rectangle(img,(x,y),(r,b),color,2)
                if len(box)==6:
                    cv2.putText(img,('R' if box[4]==0 else 'B')+f' {box[-1]:.2f}',(x,max(y-4,14)),0,.45,color,1,cv2.LINE_AA)
        x,y = int((g[0]+g[2])/2),int((g[1]+g[3])/2)
        pad = max(120,int(.85*max(g[2]-g[0],g[3]-g[1])))
        show(ax,img[max(0,y-pad):y+pad,max(0,x-pad):x+pad],f'{file}\n{label}')
    plt.show()

def training_sample(names):
    fig,axes = plt.subplots(1,len(names),figsize=(14,3.8),layout='constrained')
    for ax,name in zip(axes,names):
        c,t = name.rsplit('_',1)
        img = at(c,int(t))
        labels = (out_path(3,'annotations')/'labels'/(name+'.txt')).read_text().splitlines()
        for row in labels:
            cls,x,y,w,h = map(float,row.split())
            l,r = round(1280*(x-w/2)),round(1280*(x+w/2))
            a,b = round(720*(y-h/2)),round(720*(y+h/2))
            cv2.rectangle(img,(l,a),(r,b),(0,235,255) if cls else (255,245,0),3)
        show(ax,img,name)
    plt.show()
