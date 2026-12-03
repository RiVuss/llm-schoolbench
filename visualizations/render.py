"""Render two editorial motion studies from validated benchmark aggregates.

Usage: python visualizations/render.py [--stills-only]
Requires Pillow and ffmpeg on PATH. Fonts: Windows Segoe UI (not redistributed).
"""
import argparse
import csv
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
W, H, FPS, DURATION = 1080, 1350, 24, 16
INK = '#18212E'
MUTED = '#677182'
LINE = '#E5E8ED'
PURPLE = '#7152E8'
BLUE = '#2864D9'
TEAL = '#087F76'
CORAL = '#D65A3C'


@lru_cache(maxsize=64)
def font(size, weight='regular'):
    filename = {'regular': 'segoeui.ttf', 'bold': 'segoeuib.ttf', 'semibold': 'segoeuisl.ttf'}[weight]
    return ImageFont.truetype(str(Path('C:/Windows/Fonts') / filename), size)


def text(d, xy, value, size=28, fill=INK, bold=False, anchor=None):
    d.text(xy, value, font=font(size, 'bold' if bold else 'regular'), fill=fill, anchor=anchor)


def ease(t):
    t = max(0, min(1, t))
    return 1 - (1-t)**3


def pct(x):
    return f'{x*100:.1f}'.replace('.', ',') + '%'


def duration(seconds):
    minutes = round(seconds / 60)
    h, m = divmod(minutes, 60)
    return f'{h} h {m:02d} min' if h else f'{m} min'


def canvas():
    im = Image.new('RGB', (W, H), 'white')
    return im, ImageDraw.Draw(im)


def tag(d, label, n):
    d.rounded_rectangle((64, 56, 76, 80), radius=6, fill=PURPLE)
    text(d, (92, 52), 'LLM ZA SZKOLNĄ ŁAWĄ', 22, bold=True)
    text(d, (1016, 52), f'STUDIUM {n:02d}', 21, MUTED, anchor='ra')


def footer(d, lines):
    d.line((64, 1242, 1016, 1242), fill=LINE, width=2)
    for i, line in enumerate(lines):
        text(d, (64, 1260+i*30), line, 22, MUTED)


def load():
    with (ROOT / 'reports/model-summary.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r['run'] != 'basal-4.5b-full']
    for r in rows:
        for key in ['accuracy', 'total_response_seconds', 'mean_response_seconds']:
            r[key] = float(r[key])
    return rows


ROWS = load()
BY_RUN = {r['run']: r for r in ROWS}
LABELS = {
    'basal-11b-choice-v2': ('basal 2.0', '11B · Q5', PURPLE),
    'four-model-full-omni-max': ('basal-omni 1.0', 'max · Q6', PURPLE),
    'gemma-e4b-think512-full': ('Gemma 4 E4B', 'myślenie: 512 · Q4', BLUE),
    'four-model-full-bielik-11b': ('Bielik v3.2', '11B · Q4', TEAL),
    'gemma-12b-fast': ('Gemma 4', '12B · bez myślenia · Q4', BLUE),
    'basal-4.5b-choice-v2': ('basal 2.0', '4.5B · Q5', PURPLE),
    'four-model-full-omni-preview': ('basal-omni 2.0', 'mini preview¹ · Q6', PURPLE),
    'gemma-e4b-fast': ('Gemma 4 E4B', 'bez myślenia · Q4', BLUE),
    'bielik-one-full': ('Bielik-One', '4B · GGUF społeczności² · Q4', TEAL),
    'four-model-full-bielik-4.5b': ('Bielik v3.0', '4.5B · Q8', TEAL),
}


def overview(t):
    im, d = canvas()
    tag(d, 'ranking', 1)
    text(d, (64, 113), 'Dobry wynik.', 78, bold=True)
    text(d, (64, 201), 'W jakim czasie?', 78, bold=True)
    text(d, (68, 309), '18 821 pytań  /  10 konfiguracji  /  jeden PC', 28, MUTED)
    text(d, (106, 380), 'MODEL', 20, MUTED, bold=True)
    text(d, (721, 380), 'POPRAWNYCH', 20, MUTED, bold=True, anchor='ra')
    text(d, (1000, 380), 'CZAS ŁĄCZNY', 20, MUTED, bold=True, anchor='ra')
    for i, r in enumerate(ROWS):
        start = 0.6+i*0.42
        progress = ease((t-start)/1.2)
        if progress <= 0:
            continue
        layer = Image.new('RGBA', (W, H))
        ld = ImageDraw.Draw(layer)
        y = 418+i*70 + round((1-progress)*14)
        if i == 0:
            ld.rounded_rectangle((64, y-3, 1016, y+65), 12, fill='#F2EEFF')
        else:
            ld.line((106, y+65, 1016, y+65), fill=LINE, width=1)
        label, detail, color = LABELS[r['run']]
        text(ld, (79, y+16), f'{i+1:02}', 19, MUTED, anchor='ma')
        text(ld, (106, y+2), label, 28, bold=True)
        text(ld, (106, y+36), detail, 21, MUTED)
        x, width = 443, 155
        ld.rounded_rectangle((x,y+24,x+width,y+32),4,fill='#EDF0F4')
        ld.rounded_rectangle((x,y+24,x+width*r['accuracy']*progress,y+32),4,fill=color)
        text(ld, (721, y+10), pct(r['accuracy']*progress), 32, color, bold=True, anchor='ra')
        time_progress = ease((t-5.3-i*0.10)/1.4)
        if time_progress > 0:
            text(ld, (1000, y+4), duration(r['total_response_seconds']), 30, bold=i==0, anchor='ra')
            ld.rounded_rectangle((778,y+48,1000,y+54),3,fill='#EDF0F4')
            tw = 222*r['total_response_seconds']/max(row['total_response_seconds'] for row in ROWS)*time_progress
            ld.rounded_rectangle((778,y+48,778+max(3,tw),y+54),3,fill=color)
        layer.putalpha(layer.getchannel('A').point(lambda a: round(a*progress)))
        im = Image.alpha_composite(im.convert('RGBA'),layer).convert('RGB')
    d = ImageDraw.Draw(im)
    if t >= 7.7:
        text(d, (68, 1150), 'Wynik lidera: 66,3%. Najkrótszy przebieg: 36 min.', 27, bold=True)
        text(d, (68, 1190), 'Czas i skuteczność opisują te konkretne konfiguracje.', 25, MUTED)
    footer(d, ['¹ Jednokierunkowy GGUF.  ² Bez porównania z oficjalnym BF16.',
               'Lokalne pomiary · różne silniki i obciążenie · czas bez ładowania'])
    return im


def comparison(t):
    im, d = canvas()
    tag(d, 'thinking', 2)
    text(d, (64, 113), 'Czy warto', 82, bold=True)
    text(d, (64, 205), 'poczekać?', 82, bold=True)
    text(d, (68, 315), 'Gemma 4 E4B  /  te same 18 821 pytań', 28, MUTED)
    a = BY_RUN['gemma-e4b-fast']
    b = BY_RUN['gemma-e4b-think512-full']
    p = ease((t-1.0)/2.0)
    pt = ease((t-4)/2)
    for i, (row, color, title, engine) in enumerate([
        (a, BLUE, 'BEZ MYŚLENIA', 'Ollama'),
        (b, PURPLE, 'BUDŻET 512 TOKENÓW', 'llama.cpp'),
    ]):
        x = 64+i*488
        d.rounded_rectangle((x,404,x+464,1046),24,fill='white',outline=LINE,width=2)
        d.rounded_rectangle((x+28,435,x+38,459),5,fill=color)
        text(d, (x+50, 431), title, 22, bold=True)
        text(d, (x+28, 502), pct(row['accuracy']*p), 104, color, bold=True)
        text(d, (x+32, 635), 'poprawnych odpowiedzi', 25, MUTED)
        d.rounded_rectangle((x+32,691,x+432,703),6,fill='#EEF0F4')
        if p > 0:
            d.rounded_rectangle((x+32,691,x+32+400*row['accuracy']*p,703),6,fill=color)
        text(d, (x+32, 756), 'CZAS CAŁEGO PRZEBIEGU', 21, MUTED, bold=True)
        if pt > 0:
            text(d, (x+28, 801), duration(row['total_response_seconds']*pt), 48, bold=True)
            text(d, (x+32, 883), f"{row['mean_response_seconds']:.2f} s / pytanie".replace('.',','), 28, color)
            d.rounded_rectangle((x+32,942,x+432,950),4,fill='#EEF0F4')
            time_width = 400*row['total_response_seconds']/b['total_response_seconds']*pt
            d.rounded_rectangle((x+32,942,x+32+max(4,time_width),950),4,fill=color)
        text(d, (x+32, 980), engine, 23, MUTED)
    if t >= 7:
        gain = (b['accuracy']-a['accuracy'])*100
        ratio = b['mean_response_seconds']/a['mean_response_seconds']
        text(d, (68, 1086), f'+{gain:.1f} pp.'.replace('.',','), 58, PURPLE, bold=True)
        text(d, (558, 1086), f'{ratio:.1f}×'.replace('.',','), 58, INK, bold=True)
        text(d, (68, 1162), 'więcej poprawnych odpowiedzi', 25, MUTED)
        text(d, (558, 1162), 'dłuższy średni czas', 25, MUTED)
    footer(d, ['Tryby używały różnych silników; różnica czasu nie wynika tylko z myślenia.',
               'Lokalny PC · RTX 3070 8 GB · czas po rozgrzaniu, bez ładowania'])
    return im


def export(name, render, stills_only=False):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    render(12).save(folder / 'poster.png')
    # Storyboard for checking composition and reveal order before rendering video.
    sheet = Image.new('RGB', (1080, 675), '#E5E8ED')
    for i, moment in enumerate([0.3,2.5,5,8,12,15]):
        preview = render(moment)
        preview.thumbnail((270,337))
        sheet.paste(preview, ((i%3)*360+45,(i//3)*337))
    sheet.save(folder/'storyboard.png')
    if stills_only:
        print(f'{name}: stills ready',flush=True)
        return
    cmd = ['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-vcodec','rawvideo',
           '-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-', '-an','-c:v','libx264',
           '-preset','medium','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'video.mp4')]
    process = subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for frame in range(FPS*DURATION):
            process.stdin.write(render(frame/FPS).tobytes())
            if frame % (FPS*3) == 0:
                print(f'{name}: {frame//FPS}/{DURATION}s',flush=True)
        process.stdin.close()
        if process.wait()!=0:
            raise RuntimeError('ffmpeg failed')
    finally:
        if process.poll() is None:
            process.kill(); process.wait()
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(folder/'video.mp4'),
        '-filter_complex','fps=10,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3',
        '-loop','0',str(folder/'preview.gif')],check=True)
    print(f'{name}: video and GIF ready',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stills-only',action='store_true')
    args = parser.parse_args()
    export('01-ranking',overview,args.stills_only)
    export('02-thinking',comparison,args.stills_only)
