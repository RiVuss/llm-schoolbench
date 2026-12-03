"""Ten-configuration race, with measured traces, finish events and a champion reveal."""
import argparse
import bisect
import csv
import json
import math
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw
from render import ROOT, text, font, pct, duration, INK, MUTED, LINE, PURPLE
from race import smooth_line, fmt

OUT=Path(__file__).parent/'04-full-race'
OUT.mkdir(exist_ok=True)
W,H,FPS,SECONDS=1080,1350,24,30
SPECS=[
 ('basal-11b-choice-v2','basal 11B','#6F41E8'),
 ('four-model-full-omni-max','basal-omni max','#A148B4'),
 ('gemma-e4b-think512-full','Gemma E4B + 512','#D95B2D'),
 ('four-model-full-bielik-11b','Bielik 11B','#087F76'),
 ('gemma-12b-fast','Gemma 12B','#2563EB'),
 ('basal-4.5b-choice-v2','basal 4.5B','#9680CA'),
 ('four-model-full-omni-preview','basal-omni preview¹','#CD557F'),
 ('gemma-e4b-fast','Gemma E4B','#3888AF'),
 ('bielik-one-full','Bielik-One 4B²','#538B40'),
 ('four-model-full-bielik-4.5b','Bielik 4.5B','#63727E'),
]
RUNS=[]
aggregates={r['run']:r for r in csv.DictReader((ROOT/'reports/model-summary.csv').open(encoding='utf-8'))}
for folder,name,color in SPECS:
    rows=[json.loads(s) for s in (ROOT/'results'/folder/'answers.jsonl').read_text(encoding='utf-8').splitlines()]
    rows.sort(key=lambda r:r['index'])
    assert [r['index'] for r in rows]==list(range(18821)),folder
    times=[0.0];scores=[0]
    for r in rows:
        assert r['seconds']>=0
        times.append(times[-1]+r['seconds']);scores.append(scores[-1]+int(r['correct']))
    assert scores[-1]==int(aggregates[folder]['correct'])
    assert abs(times[-1]-float(aggregates[folder]['total_response_seconds']))<.002
    RUNS.append(dict(folder=folder,name=name,color=color,times=times,scores=scores))
LAST=max(r['times'][-1] for r in RUNS)
WINNER=max(RUNS,key=lambda r:r['scores'][-1])
SECOND=sorted(RUNS,key=lambda r:r['scores'][-1],reverse=True)[1]
assert len(RUNS)==10


def clock(t):
    knots=[(0,0),(1.2,0),(4.5,2200),(5.5,2200),(8.2,6600),(10,7350),
           (11.8,7350),(14,8500),(17.3,20700),(18.5,20700),(21.2,30000),(25,LAST),(30,LAST)]
    for (a,x),(b,y) in zip(knots,knots[1:]):
        if t<=b:return x+(y-x)*max(0,(t-a)/(b-a))
    return LAST


def crown(d,cx,cy,scale=1):
    s=scale
    d.ellipse((cx-37*s,cy-37*s,cx+37*s,cy+37*s),fill='#FFF3D1')
    p=[(-21,-10),(-13,10),(13,10),(21,-10),(7,-3),(0,-18),(-7,-3)]
    d.polygon([(cx+x*s,cy+y*s) for x,y in p],fill='#AD7707')
    d.rounded_rectangle((cx-13*s,cy+14*s,cx+13*s,cy+19*s),2,fill='#AD7707')


def draw(t):
    im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im)
    now=clock(t);finished=[r for r in RUNS if r['times'][-1]<=now]
    final=t>=25
    d.rounded_rectangle((64,52,76,76),6,fill=PURPLE)
    text(d,(92,48),'LLM ZA SZKOLNĄ ŁAWĄ',22,bold=True)
    text(d,(1016,48),'PEŁNA STAWKA · 10 KONFIGURACJI',17,MUTED,anchor='ra')
    if final:
        text(d,(64,102),'basal 11B.',66,PURPLE,bold=True)
        text(d,(64,177),'Najwyższy wynik.',66,bold=True)
        crown(d,949,174,1.2)
    else:
        text(d,(64,102),'10 konfiguracji.',66,bold=True)
        text(d,(64,177),'Jeden egzamin.',66,bold=True)
    text(d,(68,267),'18 821 pytań. Kto kończy szybko — i wysoko?',26,MUTED)
    hh=int(now//3600);mm=int(now%3600//60)
    text(d,(64,322),f'{hh:02d}:{mm:02d}',84,bold=True)
    text(d,(338,363),'godz. : min',21,MUTED)
    text(d,(1016,321),f'META  {len(finished):02d} / 10',22,bold=True,anchor='ra')
    for i,r in enumerate(RUNS):
        x=797+i*23
        fill=r['color'] if r in finished else '#EBEDF1'
        d.ellipse((x,369,x+11,380),fill=fill)
    left,right,top,bottom=110,730,472,1034
    xmax=max(.75,now/3600*1.065)
    def pos(hours,score):return (left+(right-left)*hours/xmax,bottom-(bottom-top)*score/13500)
    text(d,(left,430),'POPRAWNE ODPOWIEDZI',18,MUTED,bold=True)
    text(d,(777,430),'POSTĘP / WYNIK',18,MUTED,bold=True)
    for value in (0,4000,8000,12000):
        y=pos(0,value)[1]
        d.line((left,y,right,y),fill=LINE,width=1)
        text(d,(left-16,y-13),fmt(value),18,MUTED,anchor='ra')
    ticks=[0,.25,.5,.75] if xmax<1 else ([0,.5,1,1.5,2] if xmax<2.8 else ([0,2,4,6,8] if xmax<10 else [0,5,10,15,20,25,30]))
    for v in ticks:
        if v>xmax:continue
        text(d,(pos(v,0)[0],bottom+16),str(v).replace('.',','),19,MUTED,anchor='ma')
    text(d,(right,1081),'CZAS OD STARTU [h]',18,MUTED,anchor='ra')
    states=[]
    for r in RUNS:
        i=max(0,min(18821,bisect.bisect_right(r['times'],now)-1))
        states.append((r,i,r['scores'][i]))
    leader=max(states,key=lambda z:z[2])[0]
    # The leading trace is drawn last, so it remains visible within the pack.
    order=sorted(states,key=lambda z:(z[0] is leader,z[0] is WINNER))
    for r,i,score in order:
        points=[pos(r['times'][j]/3600,r['scores'][j]) for j in list(range(0,i,54))+[i]]
        if len(points)>1:
            smooth_line(im,points,r['color'],6 if r is leader else (4 if r is WINNER else 2))
        end=pos(r['times'][i]/3600,score)
        rad=7 if r is leader else 4
        d.ellipse((end[0]-rad-2,end[1]-rad-2,end[0]+rad+2,end[1]+rad+2),fill='white')
        d.ellipse((end[0]-rad,end[1]-rad,end[0]+rad,end[1]+rad),fill=r['color'])
        if r is leader and i==18821:
            for x in range(round(end[0])+12,round(pos(now/3600,score)[0]),14):
                d.line((x,end[1],x+5,end[1]),fill=r['color'],width=2)
    # Stable colour key with live counters; no moving list or crossing leader lines.
    for k,(r,i,score) in enumerate(states):
        y=469+k*57
        d.line((779,y+15,793,y+15),fill=r['color'],width=4)
        text(d,(803,y),r['name'],21,r['color'],bold=True)
        if i==18821:
            status=pct(score/18821)+' · '+duration(r['times'][-1]).replace(' h 00 min',' h')
        else:status=f'{fmt(i)} / 18 821 pytań'
        text(d,(803,y+28),status,18,INK)
    # Finish-event ribbon turns into a champion card only after every run ends.
    d.rounded_rectangle((64,1120,1016,1223),18,fill='#F3EFFF' if final else '#F6F7F9')
    if final:
        text(d,(88,1131),'CHAMPION TEGO LOKALNEGO TESTU',17,PURPLE,bold=True)
        text(d,(88,1158),WINNER['name'],38,bold=True)
        text(d,(702,1144),pct(WINNER['scores'][-1]/18821),48,PURPLE,bold=True,anchor='ra')
        text(d,(987,1161),duration(WINNER['times'][-1]),30,bold=True,anchor='ra')
    else:
        if now<2157.065:
            tag='START';msg='Kolejne odpowiedzi zamieniają się w punkty.'
        elif now<7190.708:
            tag='PIERWSZY NA MECIE';msg='basal 4.5B: 57,8% w 36 minut.'
        elif now<20321.692:
            tag='WYNIK DO POBICIA';msg='basal 11B: 66,3%. Skończył po 2 godzinach.'
        elif now<30000:
            tag='NAJBLIŻEJ LIDERA';msg=f"basal-omni max: tylko {WINNER['scores'][-1]-SECOND['scores'][-1]} poprawne odpowiedzi mniej."
        else:
            tag='OSTATNI PRZEBIEG';msg='Gemma z myśleniem nadal próbuje dogonić lidera.'
        text(d,(88,1131),tag,17,PURPLE,bold=True)
        text(d,(88,1164),msg,27,bold=True)
    d.line((64,1246,1016,1246),fill=LINE,width=2)
    text(d,(64,1262),'Osobne przebiegi · wspólny umowny start · zmienna prędkość · bez ładowania',19,MUTED)
    text(d,(64,1290),'LLMzSzŁ / UAM · różne silniki i obciążenie · ¹ one-way GGUF · ² społecznościowy GGUF',18,MUTED)
    return im


def render(stills=False):
    snapshot={'dataset':'amu-cai/llmzszl-dataset','questions':18821,
              'excluded':'basal-4.5b-full: earlier option-key variant, not another model',
              'runs':[dict(run=r['folder'],label=r['name'],correct=r['scores'][-1],
                      total_response_seconds=r['times'][-1],accuracy=r['scores'][-1]/18821) for r in RUNS]}
    (OUT/'data-summary.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf-8')
    draw(29).save(OUT/'poster.png')
    sheet=Image.new('RGB',(1080,1350),'#E8ECF2')
    for i,t in enumerate([2,4.7,8.5,10.5,14.3,18,21.5,24.5,29]):
        pic=draw(t);pic.thumbnail((360,450));sheet.paste(pic,((i%3)*360,(i//3)*450))
    sheet.save(OUT/'storyboard.png')
    if stills:return
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1080x1350','-r',str(FPS),'-i','-',
         '-an','-c:v','libx264','-preset','medium','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'video.mp4')]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        final=draw(29).tobytes()
        last_key=None;last_frame=None
        for i in range(FPS*SECONDS):
            t=i/FPS;key=(clock(t),t>=25)
            if t>=25:buf=final
            elif key==last_key:buf=last_frame
            else:buf=draw(t).tobytes()
            p.stdin.write(buf)
            last_key,last_frame=key,buf
            if i%(4*FPS)==0:print(f'Full race: {i//FPS}/{SECONDS}s',flush=True)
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
