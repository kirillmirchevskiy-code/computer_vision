"""Сборка двух видео из сохранённых кадров, масок, детекций, поз и отчёта."""
import json
import re
import time
from functools import lru_cache
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from matplotlib import font_manager
from coach_hw.contract import load_input,out_path
from coach_hw.keypoints import SKELETON
from demo import (CLIP,CONTACT,FIRST,LAST,PHASES,NAMES,TYPES,frame,
                  measurements,wrist_speed)

INK = '#0a1c29'
PANEL = '#112c3b'
WHITE = '#f6f7ee'
MUTED = '#afc5ce'
LIME = '#d4fa65'
TEAL = '#56e1d6'
ORANGE = '#ff9168'
RULE = '#315361'
BLACK = '#071824'

@lru_cache(None)
def font(size,bold=False):
    fp = font_manager.FontProperties(family='DejaVu Sans',weight='bold' if bold else 'normal')
    return ImageFont.truetype(font_manager.findfont(fp),size)

def txt(draw,x,y,value,size=20,color=WHITE,bold=False,anchor='lt'):
    draw.text((x,y),str(value),fill=color,font=font(size,bold),anchor=anchor)

def wrap(draw,message,width,size):
    lines=[]
    line=''
    for word in message.split():
        trial=(line+' '+word).strip()
        if line and draw.textlength(trial,font=font(size))>width:
            lines.append(line)
            line=word
        else:
            line=trial
    return lines+[line]

def encode(frames,path,fps=30):
    dst=imageio_ffmpeg.write_frames(str(path),(1280,720),fps=fps,codec='libx264',
                 pix_fmt_in='rgb24',pix_fmt_out='yuv420p',quality=None,macro_block_size=1,
                 output_params=['-crf','18','-preset','veryfast','-threads','3','-movflags','+faststart'],
                 ffmpeg_log_level='error')
    dst.send(None)
    n=0
    try:
        for img,repeats in frames:
            pixels=img.tobytes()
            for _ in range(repeats):
                dst.send(pixels)
                n+=1
    finally:
        dst.close()
    print(path.name,n,'кадров,',round(n/fps,2),'с')

class Replay:
    def __init__(self,mask_only=False):
        with np.load(out_path(1,'masks.npz')) as data:
            self.masks=data['labels']
            assert int(data['first'])==FIRST and str(data['clip'])==CLIP
        if mask_only:
            return
        self.k=load_input('poses',CLIP)
        self.player=load_input('player',CLIP).set_index('frame')
        self.boxes=json.loads(out_path(3,'video_boxes.json').read_text())
        self.passport=json.loads(out_path(6,'passport.json').read_text())
        self.stages=[self.passport['phases'][s]['frame'] for s in PHASES]
        self.title=TYPES[self.passport['type']]
        self.v=wrist_speed(self.k)

    def overlay(self,t,full=True):
        img=frame(t)
        mask=self.masks[t-FIRST]
        for cls,col,alpha in [(1,(212,202,15),.37 if full else .57),(2,(70,105,255),.74)]:
            region=(mask==cls).astype('uint8')
            contours,_=cv2.findContours(region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            x,y,w,h=cv2.boundingRect(region)
            if w:
                part=img[y:y+h,x:x+w]
                on=region[y:y+h,x:x+w]>0
                part[on]=part[on]*(1-alpha)+np.array(col)*alpha
                cv2.drawContours(img,contours,-1,col,1,cv2.LINE_AA)
        if full:
            x,y,r,b=self.player.loc[t].astype(int)
            cv2.rectangle(img,(x,y),(r,b),(214,225,86),1,cv2.LINE_AA)
            kp=self.k[t]
            for a,b in SKELETON:
                if min(kp[a,2],kp[b,2])<.3:
                    continue
                qa,qb=[tuple(np.rint(kp[u,:2]).astype(int)) for u in (a,b)]
                cv2.line(img,qa,qb,(35,21,6),4,cv2.LINE_AA)
                cv2.line(img,qa,qb,(104,249,216),2,cv2.LINE_AA)
            for x,y,p in kp[5:]:
                if p>=.3:
                    cv2.circle(img,(round(x),round(y)),3,(255,255,255),-1,cv2.LINE_AA)
            for category,color in [(0,(80,132,255)),(1,(55,255,255))]:
                det=next((d for d in self.boxes[str(t)] if d[4]==category and d[5]>=.20),None)
                if det is None:
                    continue
                x,y,r,b=map(round,det[:4])
                cv2.rectangle(img,(x,y),(r,b),color,2,cv2.LINE_AA)
                if category==1:
                    cv2.circle(img,((x+r)//2,(y+b)//2),max(13,r-x),color,1,cv2.LINE_AA)
        return Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))

    def mask_frames(self):
        for t in range(FIRST,LAST+1):
            img=self.overlay(t,False).crop((150,135,950,585)).resize((1280,720),Image.Resampling.LANCZOS)
            d=ImageDraw.Draw(img)
            d.rounded_rectangle((24,23,454,76),radius=10,fill=INK)
            txt(d,42,39,'Игрок',21,TEAL,True)
            txt(d,146,39,'Ракетка',21,ORANGE,True)
            txt(d,294,39,f'Кадр {t}',21,WHITE)
            yield img,1

    def graph(self,draw,t):
        x0,x1,y0,y1=844,1234,508,618
        x=lambda u:x0+(u-FIRST)*(x1-x0)/(LAST-FIRST)
        y=lambda u:y1-float(self.v[u])/max(self.v[FIRST:LAST+1])*(y1-y0)
        for a in [y0,(y0+y1)/2,y1]:
            draw.line((x0,a,x1,a),fill=RULE)
        pts=[(x(i),y(i)) for i in range(FIRST,LAST+1)]
        draw.line(pts,fill='#5f8792',width=3)
        if t>FIRST:
            draw.line(pts[:t-FIRST+1],fill=TEAL,width=3)
        draw.line((x(CONTACT),y0-4,x(CONTACT),y1+5),fill=ORANGE,width=2)
        draw.ellipse((x(t)-6,y(t)-6,x(t)+6,y(t)+6),fill=LIME)
        for a in [FIRST,CONTACT,LAST]:
            txt(draw,x(a),633,str(a),16,ORANGE if a==CONTACT else MUTED,anchor='mt')

    def detail(self,t):
        im=Image.new('RGB',(1280,720),INK)
        d=ImageDraw.Draw(im)
        im.paste(self.overlay(t).crop((230,142,870,590)).resize((800,560),Image.Resampling.LANCZOS),(0,80))
        txt(d,34,26,self.title,30,WHITE,True)
        txt(d,778,33,'ПОВТОР  ×0,2     /     '+CLIP,17,MUTED,True,'rt')
        txt(d,840,31,'КАДР  '+str(t),18,TEAL,True)
        txt(d,1237,31,'30 кадров/с',18,MUTED,False,'rt')
        d.rectangle((800,80,1279,719),fill=PANEL)
        a,b,c,e=self.stages
        phase=('Подготовка' if t<a else 'Замах' if t<b else 'Разгон' if t<c else
               'Контакт' if t==c else 'Завершение' if t<=e else 'Возврат в стойку')
        if t in self.stages:
            phase=NAMES[self.stages.index(t)]
        txt(d,842,110,phase,32,LIME,True)
        txt(d,843,162,'Углы в плоскости кадра',19,MUTED)
        angles=measurements(self.k,t)
        for i,(name,key) in enumerate([('Правый локоть','elbow'),('Правое плечо','shoulder'),
                                      ('Правое колено','knee'),('Наклон корпуса','tilt')]):
            row=angles[key]
            y=208+49*i
            d.line((842,y-13,1236,y-13),fill=RULE)
            txt(d,843,y,name,22)
            val=f"{row['deg']:.1f}°"+('' if row['reliable'] else ' *')
            txt(d,1234,y,val,23,WHITE if row['reliable'] else ORANGE,True,'rt')
        txt(d,843,409,'* низкая уверенность',16,MUTED)
        txt(d,843,459,'Кисть',21,WHITE,True)
        txt(d,1235,457,f'{self.v[t]:.0f} пикс./с',24,TEAL,True,'rt')
        self.graph(d,t)
        txt(d,844,672,'Контакт отмечен оранжевой линией',17,MUTED)
        for x,col,label in [(36,TEAL,'Игрок'),(194,LIME,'Скелет'),(360,ORANGE,'Ракетка'),(553,'#ffff48','Мяч')]:
            d.ellipse((x,672,x+12,684),fill=col)
            txt(d,x+24,668,label,19)
        return im

    def overview(self,t):
        im=Image.new('RGB',(1280,720),INK)
        im.paste(self.overlay(t,False).crop((166,118,886,622)).resize((900,630)),(0,90))
        d=ImageDraw.Draw(im)
        txt(d,34,26,'Цифровой тренер по теннису',34,WHITE,True)
        txt(d,1242,34,'01   /   ВИД СБОКУ',18,TEAL,True,'rt')
        txt(d,932,129,self.title,38,LIME,True)
        txt(d,932,194,CLIP+'   /   30 кадров/с',19,MUTED)
        for i,(col,label,desc) in enumerate([(TEAL,'Игрок','Рамка и маска'),(ORANGE,'Ракетка','Маска на замахе'),
                                               (WHITE,'Суставы','17 точек позы'),(LIME,'Контакт',f'Прогноз в кадре {CONTACT}')]):
            y=265+101*i
            d.line((931,y-18,1242,y-18),fill=RULE)
            txt(d,932,y,label,23,col,True)
            txt(d,932,y+38,desc,18,MUTED)
        txt(d,933,673,'Повтор  ×0,5',18,MUTED)
        return im

    def table(self):
        im=Image.new('RGB',(1280,720),INK)
        d=ImageDraw.Draw(im)
        txt(d,38,34,'Четыре фазы удара',36,WHITE,True)
        txt(d,1240,45,'02   /   '+self.title.upper(),18,TEAL,True,'rt')
        for i,t in enumerate(self.stages):
            x=36+i*306
            cx=int(self.player.loc[t,['x1','x2']].mean())
            crop=self.overlay(t).crop((cx-168,184,cx+168,544))
            im.paste(crop.resize((288,309),Image.Resampling.LANCZOS),(x,103))
            txt(d,x,438,NAMES[i],23,LIME if t==CONTACT else WHITE,True)
            txt(d,x,478,'Кадр '+str(t),18,MUTED)
            a=self.passport['phases'][PHASES[i]]
            val=a['angles']['elbow']
            s=f"{val['deg']:.1f}°" if val['reliable'] else 'неуверенно'
            txt(d,x,527,'Локоть  '+s,20)
            txt(d,x,565,f"Кисть  {a['wrist_px_s']:.0f} пикс./с",20,TEAL)
        d.line((36,614,1236,614),fill=RULE)
        txt(d,36,645,'На завершении кисть частично скрыта. По одному ракурсу нельзя определить угол в 3D.',20,MUTED)
        return im

    def report(self):
        message=out_path(6,'report.txt').read_text().strip()
        lines=[s.strip() for s in re.split(r'(?m)^\s*\d+[.)]\s*',message) if s.strip()]
        review=out_path(6,'review.txt').read_text().strip().splitlines()
        assert len(lines)==len(review)==4
        im=Image.new('RGB',(1280,720),INK)
        d=ImageDraw.Draw(im)
        txt(d,40,33,'Разбор форхенда',36,WHITE,True)
        txt(d,1240,45,'03   /   ПРОВЕРКА ПО ПАСПОРТУ',18,TEAL,True,'rt')
        txt(d,98,105,'Ответ Qwen3-1.7B',23,WHITE,True)
        txt(d,685,105,'Сверка с измерениями',23,TEAL,True)
        for i,(message,check) in enumerate(zip(lines,review)):
            top=148+i*126
            d.line((40,top,1240,top),fill=RULE)
            col=[ORANGE,TEAL,TEAL,LIME][i]
            txt(d,40,top+22,f'{i+1:02}',21,col,True)
            for x,body,colour in [(98,message,WHITE),(685,check,col)]:
                wrapped=wrap(d,body,537,21)
                assert len(wrapped)<=4
                for j,line in enumerate(wrapped):
                    txt(d,x,top+19+j*26,line,21,colour)
        d.line((40,652,1240,652),fill=RULE)
        txt(d,40,677,'Источник видео  ·  COURT LEVEL TENNIS — Liam Apilado   /   sinner_1   /   кадры 270–344',17,MUTED)
        yield im,660

    def final_frames(self):
        for t in range(FIRST,LAST+1):
            yield self.overview(t),2
        for t in range(FIRST,LAST+1):
            yield self.detail(t),5+(42 if t in self.stages else 0)
        yield self.table(),195
        yield from self.report()

def mask_only():
    return Replay(mask_only=True).mask_frames()

def render_all():
    ts=time.perf_counter()
    replay=Replay()
    encode(replay.mask_frames(),out_path(1,'mask.mp4'))
    encode(replay.final_frames(),out_path(6,'passport.json').parents[1]/'final.mp4')
    out_path(6,'render_runtime.txt').write_text(str(time.perf_counter()-ts))

if __name__=='__main__':
    render_all()
