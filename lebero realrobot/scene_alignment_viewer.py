"""Camera-only demonstration alignment viewer. No robot/serial imports or writes."""
import argparse
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
SIZE = (160, 120)
RECORDINGS = ('154233', '165240', '165406', '225720')


def read_image(path):
    im=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    if im is None:raise ValueError(f'Cannot read image: {path}')
    return im


def small(im):
    return cv2.GaussianBlur(cv2.resize(im,SIZE,interpolation=cv2.INTER_AREA),(3,3),0).astype(np.float32)


def compensate(images):
    # Optional global luminance offset only. No registration/warping.
    grey=images.mean(axis=-1,keepdims=True)
    return images-grey.mean(axis=(-3,-2),keepdims=True)


def difference(reference,live,brightness=False):
    a,b=reference,live
    if brightness:a,b=compensate(a),compensate(b)
    return np.abs(a-b).mean(axis=-1)


def heatmap(error,red_at=64.):
    # Fixed physical pixel-difference scale, never per-frame min/max scaling.
    stops=np.array([[235,99,37],[220,195,65],[100,220,245],[50,60,230]],np.float32) # BGR
    x=np.clip(error/red_at,0,1)*3
    lo=np.minimum(x.astype(int),2);f=(x-lo)[...,None]
    return np.rint(stops[lo]*(1-f)+stops[lo+1]*f).astype(np.uint8)


class References:
    def __init__(self,root,max_seconds=2.,stride=1):
        review=json.loads((ROOT/'training/tape_e2e_data_review.json').read_text(encoding='utf-8'))
        self.items=[];images=[]
        for suffix in RECORDINGS:
            name='trajectory_20260919_'+suffix
            folder=root/name
            rows=[json.loads(x) for x in (folder/'trajectory.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
            end=review['episodes'][name]['stop_exclusive']
            role=review['physical_views']['global'] # Verified by actual image contents.
            for i in range(0,min(len(rows),end),stride):
                elapsed=rows[i]['t']-rows[0]['t']
                if max_seconds>0 and elapsed>max_seconds:break
                path=folder/rows[i]['images'][role]
                im=read_image(path)
                self.items.append(dict(recording=name,frame=i,seconds=elapsed,path=str(path),stored_role=role))
                images.append(small(im))
        if not images:raise ValueError('No reference frames')
        self.images=np.stack(images)

    def match(self,live,roi=None,brightness=False):
        errors=difference(self.images,small(live)[None],brightness)
        if roi is not None:
            x0,y0,x1,y1=roi
            scores=errors[:,y0:y1,x0:x1].mean(axis=(1,2))
        else:scores=errors.mean(axis=(1,2))
        return int(np.argmin(scores)),scores,errors


class GlobalCamera:
    def __init__(self,binding):
        from tape_camera_binding import enumerate_dshow
        spec=json.loads(binding.read_text(encoding='utf-8'))['views']['global']
        matches=[d for d in enumerate_dshow() if d.get('device_path','').casefold()==spec['device_path'].casefold()]
        if len(matches)!=1:raise RuntimeError('Verified global camera unavailable; refusing webcam fallback')
        self.spec=matches[0];self.lock=threading.Lock();self.stop_event=threading.Event()
        self.frame=None;self.stamp=0.;self.error=None
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()

    def run(self):
        cap=cv2.VideoCapture(self.spec['index'],cv2.CAP_DSHOW)
        try:
            cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480);cap.set(cv2.CAP_PROP_FPS,15)
            if not cap.isOpened():raise RuntimeError('Cannot open global camera; close recorder/inference first')
            while not self.stop_event.is_set():
                ok,im=cap.read()
                if not ok:raise RuntimeError('Global camera stopped returning frames')
                with self.lock:self.frame=im;self.stamp=time.monotonic()
        except Exception as exc:
            with self.lock:self.error=str(exc)
        finally:cap.release()

    def snapshot(self):
        with self.lock:
            age=time.monotonic()-self.stamp
            if self.error:return None,age,self.error
            if self.frame is None:return None,age,'Waiting for camera'
            if age>.5:return None,age,'Camera stale: no current image'
            return self.frame.copy(),age,None

    def close(self):
        self.stop_event.set();self.thread.join(timeout=2)


class Viewer:
    def __init__(self,pg,refs,args):
        self.pg=pg;self.refs=refs;self.args=args
        self.screen=pg.display.set_mode((1280,790))
        pg.display.set_caption('LiteC-WAM | Camera alignment only — NO ROBOT CONTROL')
        font_path=Path('C:/Windows/Fonts/msyh.ttc')
        self.fonts={n:pg.font.Font(str(font_path) if font_path.exists() else None,n) for n in (16,19,24)}
        self.locked=False;self.overlay=True;self.brightness=False;self.roi=None;self.drag=None
        self.selected=0;self.live=None;self.scores=None;self.errors=None;self.ref_image=None;self.ref_index=None
        self.panels=[pg.Rect(20,135,610,458),pg.Rect(650,135,610,458)]
        self.buttons={};self.message='拖动任意画面框选比较区域；只比较同位置像素，不自动移动或配准图片。'

    def text(self,s,x,y,size=19,color=(37,48,62)):
        self.screen.blit(self.fonts[size].render(s,True,color),(x,y))

    def update(self,live):
        self.live=live
        best,self.scores,self.errors=self.refs.match(live,self.roi,self.brightness)
        if not self.locked:self.selected=best
        if self.ref_index!=self.selected:
            self.ref_image=read_image(Path(self.refs.items[self.selected]['path']));self.ref_index=self.selected

    def draw_image(self,im,rect):
        rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        surf=self.pg.image.frombuffer(rgb.tobytes(),(rgb.shape[1],rgb.shape[0]),'RGB')
        self.screen.blit(self.pg.transform.smoothscale(surf,rect.size),rect)

    def draw(self,error=None,age=0):
        pg=self.pg;self.screen.fill((245,247,250))
        self.text('LiteC-WAM  |  全局画面对齐',20,16,24)
        self.text('仅相机 · 不控制机械臂',1010,21,19,(34,111,98))
        labels=[('lock','解锁参考 [L]' if self.locked else '锁定参考 [L]'),('heat','热图开关 [H]'),('brightness','亮度补偿 [B]'),('clear','清除框选 [C]'),('prev','上一帧 [←]'),('next','下一帧 [→]'),('save','保存 [S]')]
        self.buttons={}
        for i,(key,label) in enumerate(labels):
            rect=pg.Rect(20+i*177,57,166,34);self.buttons[key]=rect
            active=(key=='lock' and self.locked) or (key=='heat' and self.overlay) or (key=='brightness' and self.brightness)
            pg.draw.rect(self.screen,(218,235,248) if active else (230,234,240),rect,border_radius=5)
            self.text(label,rect.x+9,rect.y+6,16)
        self.text('示教参考'+(' · 已锁定' if self.locked else ' · 当前最小图像差异'),20,103)
        self.text(('离线截图' if self.args.offline_image else '实时全局相机')+(' + 差异热图' if self.overlay else ' · 原始画面'),650,103)
        if self.ref_image is not None:self.draw_image(self.ref_image,self.panels[0])
        if self.live is not None and not error:
            im=self.live.copy()
            if self.overlay:
                colored=cv2.resize(heatmap(self.errors[self.selected],self.args.red_at),(im.shape[1],im.shape[0]))
                im=cv2.addWeighted(im,.60,colored,.40,0)
            self.draw_image(im,self.panels[1])
        else:
            pg.draw.rect(self.screen,(42,47,55),self.panels[1]);self.text('没有可用的实时画面',800,320,24,(255,215,180))
        if self.roi:
            x0,y0,x1,y1=self.roi
            for rect in self.panels:pg.draw.rect(self.screen,(250,181,53),pg.Rect(rect.x+x0/160*rect.w,rect.y+y0/120*rect.h,(x1-x0)/160*rect.w,(y1-y0)/120*rect.h),2)
        if self.drag:
            start,panel=self.drag;end=pg.mouse.get_pos();pg.draw.rect(self.screen,(250,181,53),pg.Rect(min(start[0],end[0]),min(start[1],end[1]),abs(start[0]-end[0]),abs(start[1]-end[1])),2)
        if self.scores is not None:
            item=self.refs.items[self.selected]
            self.text(f"{item['recording']}  /  帧 {item['frame']}  /  {item['seconds']:.2f} s",20,605,16)
            self.text(f"平均图像差异：{self.scores[self.selected]:.2f} / 255  ·  候选 {len(self.refs.items)} 帧",650,605,19)
        gradient=heatmap(np.linspace(0,self.args.red_at,420,dtype=np.float32)[None].repeat(16,axis=0),self.args.red_at)
        self.draw_image(gradient,pg.Rect(20,646,420,16))
        self.text('蓝：差异小',20,668,16);self.text(f'红：差异 ≥ {self.args.red_at:g}/255',275,668,16)
        self.text('固定色标；热图不随每帧自动拉伸。',470,646,16)
        scope=f'前 {self.args.max_seconds:g} 秒' if self.args.max_seconds>0 else '全部已审核任务片段'
        self.text(f'搜索范围：{scope}  |  '+('已做全局亮度补偿' if self.brightness else '原始亮度/颜色差异'),470,672,16)
        self.text('图像差异 ≠ 模型动作误差或成功率。光照、遮挡、机械臂姿态也会变红。',20,707,19)
        self.text(error or self.message,20,744,16,(177,47,47) if error else (65,80,100))
        pg.display.flip()

    def action(self,key):
        if key=='lock':self.locked=not self.locked
        elif key=='heat':self.overlay=not self.overlay
        elif key=='brightness':self.brightness=not self.brightness
        elif key=='clear':self.roi=None
        elif key in ('prev','next'):
            self.locked=True;self.selected=(self.selected+(1 if key=='next' else -1))%len(self.refs.items)
        elif key=='save' and self.live is not None and self.errors is not None:
            out=ROOT/'alignment_snapshots'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
            for name,im in [('live',self.live),('reference',self.ref_image),('heatmap',heatmap(self.errors[self.selected],self.args.red_at))]:
                ok,encoded=cv2.imencode('.png',im)
                if not ok:raise RuntimeError('Image encoding failed')
                (out/(name+'.png')).write_bytes(encoded.tobytes())
            meta=dict(reference=self.refs.items[self.selected],score=float(self.scores[self.selected]),roi=self.roi,brightness_compensation=self.brightness,red_at=self.args.red_at,offline=bool(self.args.offline_image),robot_commands_sent=False)
            (out/'comparison.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
            self.pg.image.save(self.screen,str(out/'viewer.png'));self.message='已保存到 alignment_snapshots/'+out.name

    def event(self,e):
        pg=self.pg
        if e.type==pg.KEYDOWN:
            keys={pg.K_l:'lock',pg.K_h:'heat',pg.K_b:'brightness',pg.K_c:'clear',pg.K_s:'save',pg.K_LEFT:'prev',pg.K_RIGHT:'next'}
            if e.key in keys:self.action(keys[e.key])
        if e.type==pg.MOUSEBUTTONDOWN and e.button==1:
            for key,rect in self.buttons.items():
                if rect.collidepoint(e.pos):self.action(key);return
            for panel in self.panels:
                if panel.collidepoint(e.pos):self.drag=(e.pos,panel);break
        if e.type==pg.MOUSEBUTTONUP and e.button==1 and self.drag:
            start,panel=self.drag;self.drag=None
            p0=np.clip([(start[0]-panel.x)/panel.w,(start[1]-panel.y)/panel.h],0,1)
            p1=np.clip([(e.pos[0]-panel.x)/panel.w,(e.pos[1]-panel.y)/panel.h],0,1)
            lo=np.floor(np.minimum(p0,p1)*SIZE).astype(int);hi=np.ceil(np.maximum(p0,p1)*SIZE).astype(int)
            if min(hi-lo)>=3:self.roi=tuple(int(x) for x in (*lo,*hi))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recordings',type=Path,default=ROOT/'recordings')
    p.add_argument('--binding',type=Path,default=ROOT/'probe_output/current_camera_identity_20260921_b/verified_binding.json')
    p.add_argument('--max-seconds',type=float,default=2.,help='0 = all reviewed frames')
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--red-at',type=float,default=64.)
    p.add_argument('--offline-image',type=Path)
    p.add_argument('--preview-out',type=Path)
    args=p.parse_args()
    if args.stride<1 or args.max_seconds<0 or not 0<args.red_at<=255:p.error('Invalid comparison settings')
    if args.preview_out and not args.offline_image:p.error('preview-out requires offline-image')
    if args.preview_out:os.environ['SDL_VIDEODRIVER']='offscreen'
    import pygame as pg
    cv2.setNumThreads(1);refs=References(args.recordings,args.max_seconds,args.stride)
    pg.init();app=Viewer(pg,refs,args);camera=None;error=None
    try:
        if args.offline_image:offline=read_image(args.offline_image)
        else:camera=GlobalCamera(args.binding)
        clock=pg.time.Clock();running=True;next_match=0.
        while running:
            for event in pg.event.get():
                if event.type==pg.QUIT or (event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE):running=False
                else:app.event(event)
            if time.monotonic()>=next_match:
                live,age,error=camera.snapshot() if camera else (offline,0.,None)
                if live is not None:app.update(live)
                else:app.live=None # Never display a frozen old picture as live.
                next_match=time.monotonic()+.15
            app.draw(error)
            if args.preview_out:
                args.preview_out.parent.mkdir(parents=True,exist_ok=True)
                pg.image.save(app.screen,str(args.preview_out));break
            clock.tick(30)
    finally:
        if camera:camera.close()
        pg.quit()

if __name__=='__main__':main()
