"""Export full-size sharing stills from the approved 60 fps film."""

from pathlib import Path
import subprocess


DELIVERABLES = Path(__file__).resolve().parents[1] / 'deliverables'
FRAMES = {
    '01-fast-first': 160,
    '02-race-finish': 925,
    '03-accuracy-vs-speed': 1250,
    '04-route-close-calls': 1735,
    '05-full-results': 2180,
}


def main():
    video = DELIVERABLES / 'fast-first-cutoff-labels.mp4'
    output = DELIVERABLES / 'keyframes'
    output.mkdir(exist_ok=True)
    for label, frame in FRAMES.items():
        subprocess.run([
            'ffmpeg', '-v', 'error', '-y', '-i', str(video),
            '-vf', f'select=eq(n\\,{frame}),scale=in_color_matrix=bt709',
            '-frames:v', '1', '-update', '1', str(output / f'{label}.png'),
        ], check=True)


if __name__ == '__main__':
    main()
