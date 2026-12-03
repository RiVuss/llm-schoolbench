"""Replay measured cumulative correct answers against cumulative request time."""
import argparse
import bisect
import json
import math
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw
from render import ROOT, font, text, ease, pct, duration, INK, MUTED, LINE, PURPLE, TEAL, CORAL

OUT = Path(__file__).parent / '03-race'
OUT.mkdir(exist_ok=True)
W,H,FPS,SECONDS=1080,1350,24,24
SPECS=[
 ('basal-11b-choice-v2','basal 11B',PURPLE,8),
 ('basal-4.5b-choice-v2','basal 4.5B','#A38ADC',4),
 ('four-model-full-bielik-11b','Bielik 11B',TEAL,5),
 ('gemma-e4b-think512-full','Gemma + myślenie',CORAL,5),
]
RUNS=[]
for folder,name,color,width in SPECS:
    rows=[json.loads(s) for s in (ROOT/'results'/folder/'answers.jsonl').read_text(encoding='utf-8').splitlines()]
    rows.sort(key=lambda r:r['index'])
    assert len(rows)==18821 and [r['index'] for r in rows]==list(range(18821))
    times=[0.0];scores=[0]
    for row in rows:
        times.append(times[-1]+row['seconds']);scores.append(scores[-1]+int(row['correct']))
    RUNS.append(dict(name=name,color=color,width=width,times=times,scores=scores))
LAST=max(r['times'][-1] for r in RUNS)


def clock(t):
    # Changing playback speed buys readable pauses; chart axes always show real hours.
    knots=[(0,0),(1.2,0),(5,2200),(9,7350),(10.8,7350),(14.6,30000),(18.8,LAST),(24,LAST)]
    for (a,x),(b,y) in zip(knots,knots[1:]):
        if t<=b:return x+(y-x)*max(0,(t-a)/(b-a))
    return LAST


def fmt(n):return f'{n:,}'.replace(',',' ')


def smooth_line(im, points, color, width):
    # Supersample just the line's bounding box so diagonals remain clean in video.
    x0=max(0,int(min(x for x,y in points))-width)
    y0=max(0,int(min(y for x,y in points))-width)
    x1=min(W,int(max(x for x,y in points))+width+1)
    y1=min(H,int(max(y for x,y in points))+width+1)
    scale=3
    layer=Image.new('RGBA',((x1-x0)*scale,(y1-y0)*scale))
    ld=ImageDraw.Draw(layer)
    ld.line([((x-x0)*scale,(y-y0)*scale) for x,y in points],fill=color,width=width*scale,joint='curve')
    layer=layer.resize((x1-x0,y1-y0),Image.Resampling.LANCZOS)
    im.paste(layer,(x0,y0),layer)


def frame(t):
    im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im)
    elapsed=clock(t)
    d.rounded_rectangle((64,56,76,80),6,fill=PURPLE)
    text(d,(92,52),'LLM ZA SZKOLNĄ ŁAWĄ',22,bold=True)
    text(d,(1016,52),'ODTWORZENIE PRZEBIEGÓW',18,MUTED,anchor='ra')
    text(d,(64,113),'Szybkość to dopiero',64,bold=True)
    text(d,(64,187),'połowa historii.',64,bold=True)
    text(d,(68,278),'18 821 pytań. Liczą się poprawne odpowiedzi.',27,MUTED)
    text(d,(68,342),'WSPÓLNY ZEGAR',19,MUTED,bold=True)
    hh=int(elapsed//3600);mm=int(elapsed%3600//60)
    text(d,(64,369),f'{hh:02d}:{mm:02d}',100,bold=True)
    text(d,(392,425),'godziny : minuty',23,MUTED)
    if elapsed<2157:
        msg='Jeden zestaw pytań. Cztery różne tempa.'
    elif elapsed<7191:
        msg='basal 4.5B oddaje pracę po 36 minutach.'
    elif elapsed<29316:
        msg='basal 11B już skończył. Reszta wciąż odpowiada.'
    elif elapsed<LAST:
        msg='Mija noc. Gemma z myśleniem nadal pracuje.'
    else:
        msg='Wszyscy skończyli. basal 11B pozostał najwyżej.'
    text(d,(68,505),msg,25,INK,bold=True)
    left,right,top,bottom=110,740,608,1030
    xmax=max(0.75,elapsed/3600*1.06)
    def pos(hours,score):return (left+(right-left)*hours/xmax,bottom-(bottom-top)*score/13500)
    text(d,(left,562),'POPRAWNE ODPOWIEDZI',18,MUTED,bold=True)
    for value in (0,4000,8000,12000):
        y=pos(0,value)[1]
        d.line((left,y,right,y),fill=LINE,width=1)
        text(d,(left-16,y-13),fmt(value),18,MUTED,anchor='ra')
    ticks= [0,.25,.5,.75] if xmax<1 else ([0,.5,1,1.5,2] if xmax<2.8 else ([0,2,4,6,8] if xmax<10 else [0,5,10,15,20,25,30]))
    for v in ticks:
        if v>xmax:continue
        x=pos(v,0)[0]
        text(d,(x,bottom+16),str(v).replace('.',','),19,MUTED,anchor='ma')
    text(d,(right,1080),'CZAS OD STARTU [h]',18,MUTED,anchor='ra')
    # Label positions follow score order, with enough separation to remain legible.
    state=[]
    for r in RUNS:
        i=bisect.bisect_right(r['times'],elapsed)-1;i=max(0,min(i,18821))
        score=r['scores'][i];finished=i==18821
        end=pos(r['times'][i]/3600,score)
        indices=list(range(0,i,36))+[i]
        pts=[pos(r['times'][j]/3600,r['scores'][j]) for j in indices]
        if len(pts)>1:
            smooth_line(im,pts,r['color'],r['width'])
        if finished:
            # A quiet plateau makes completion visible while other models continue.
            for x in range(round(end[0])+10,round(pos(elapsed/3600,score)[0]),14):
                d.line((x,end[1],x+5,end[1]),fill=r['color'],width=2)
        rad=8 if r['width']==8 else 6
        d.ellipse((end[0]-rad-5,end[1]-rad-5,end[0]+rad+5,end[1]+rad+5),fill='white')
        d.ellipse((end[0]-rad,end[1]-rad,end[0]+rad,end[1]+rad),fill=r['color'])
        state.append((score,r,i,finished,end))
    state.sort(key=lambda z:z[0],reverse=True)
    ys=[]
    for score,r,i,finished,end in state:
        target=max(top+4,end[1]-24)
        if ys:target=max(target,ys[-1]+94)
        ys.append(target)
    if ys and ys[-1]>bottom-55:
        shift=ys[-1]-(bottom-55);ys=[y-shift for y in ys]
    for (_,r,i,finished,end),y in zip(state,ys):
        if elapsed==0:continue
        d.line((end,(760,end[1]),(778,y+27)),fill=r['color'],width=1)
        text(d,(790,y),r['name'],23,r['color'],bold=True)
        status=pct(r['scores'][-1]/18821)+' · koniec' if finished else f'{fmt(i)} / 18 821'
        text(d,(790,y+33),status,22,INK)
        if finished:text(d,(790,y+62),duration(r['times'][-1]),18,MUTED)
    if t<9:
        text(d,(68,1140),'Każdy punkt na linii to zdobyta poprawna odpowiedź.',24,MUTED)
        text(d,(68,1180),'Oś czasu rozszerza się wraz z trwaniem przebiegów.',24,MUTED)
    elif t<18.8:
        text(d,(68,1116),'66,3%',66,PURPLE,bold=True)
        text(d,(330,1138),'basal 11B · 2 godziny · egzamin skończony',26,bold=True)
        text(d,(68,1200),'Czy dłuższe czekanie pozwoli pozostałym go dogonić?',24,MUTED)
    else:
        text(d,(68,1116),'+245',64,PURPLE,bold=True)
        text(d,(68,1190),'poprawnych vs Gemma z myśleniem',22,MUTED)
        text(d,(604,1116),'15,4×',64,INK,bold=True)
        text(d,(604,1190),'krótszy czas całego przebiegu',22,MUTED)
    d.line((64,1242,1016,1242),fill=LINE,width=2)
    text(d,(64,1260),'Osobne lokalne przebiegi ustawione na wspólny start. Zmienna prędkość filmu.',20,MUTED)
    text(d,(64,1291),'Dane: LLMzSzŁ / UAM · różne silniki i obciążenie · czas bez ładowania',20,MUTED)
    return im


def render(stills=False):
    frame(23).save(OUT/'poster.png')
    sheet=Image.new('RGB',(1080,900),'#E8ECF2')
    for i,t in enumerate([3,5,9.5,14.7,18.9,23]):
        im=frame(t);im.thumbnail((360,450));sheet.paste(im,((i%3)*360,(i//3)*450))
    sheet.save(OUT/'storyboard.png')
    if stills:return
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1080x1350','-r',str(FPS),'-i','-',
         '-an','-c:v','libx264','-preset','medium','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'video.mp4')]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        final=frame(23).tobytes()
        for i in range(FPS*SECONDS):
            p.stdin.write(final if i/FPS>=19 else frame(i/FPS).tobytes())
            if i%(4*FPS)==0:print(f'Race: {i//FPS}/{SECONDS}s',flush=True)
        p.stdin.close()
        if p.wait():raise RuntimeError('ffmpeg failed')
    finally:
        if p.poll() is None:p.kill();p.wait()
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(OUT/'video.mp4'),'-filter_complex',
      'fps=12,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3',
      '-loop','0',str(OUT/'preview.gif')],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stills-only',action='store_true')
    render(p.parse_args().stills_only)
