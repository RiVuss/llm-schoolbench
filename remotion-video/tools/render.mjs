import {spawnSync} from 'node:child_process';
import {closeSync, mkdirSync, mkdtempSync, openSync, readdirSync, readFileSync, renameSync, unlinkSync, rmdirSync} from 'node:fs';
import {createRequire} from 'node:module';
import {dirname, join, relative, resolve} from 'node:path';

const require = createRequire(import.meta.url);
const mode = process.argv[2];
if (mode !== 'preview' && mode !== 'final') throw new Error('Choose preview or final.');

const preview = mode === 'preview';
const output = resolve(preview ? '.tmp/preview.mp4' : 'deliverables/fast-first-cutoff-labels.mp4');
mkdirSync(dirname(output), {recursive: true});
const scratch = resolve('.tmp');
mkdirSync(scratch, {recursive: true});
const staging = mkdtempSync(join(scratch, `${mode}-`));
const log = join(staging, 'remotion.log');
const cli = join(dirname(require.resolve('@remotion/cli/package.json')), 'remotion-cli.js');

console.log(`Rendering ${mode} frames. Log at ${relative(process.cwd(), log)}`);
const stream = openSync(log, 'w');
const rendered = spawnSync(process.execPath, [
  cli, 'render', 'src/index.ts', 'TheClockChangesTheWinner', staging,
  '--sequence', '--image-sequence-pattern=frame-[frame].[ext]', '--concurrency=4',
  ...(preview ? ['--scale=0.4', '--image-format=jpeg', '--jpeg-quality=92', '--is-production=false'] : ['--image-format=png']),
], {stdio: ['ignore', stream, stream]});
closeSync(stream);
if (rendered.status !== 0) {
  process.stderr.write(readFileSync(log, 'utf8').split(/\r?\n/).slice(-30).join('\n'));
  throw rendered.error ?? new Error(`Remotion exited with status ${rendered.status}.`);
}

const frames = readdirSync(staging).filter((name) => /^frame-\d+\.(jpeg|jpg|png)$/.test(name)).sort();
const first = frames[0]?.match(/^frame-(\d+)\.(\w+)$/);
if (!first || frames.length !== 2400) throw new Error(`Expected 2400 frames, found ${frames.length}.`);
const pattern = join(staging, `frame-%0${first[1].length}d.${first[2]}`);
const encoded = join(staging, 'encoded.mp4');
console.log(`Encoding ${frames.length} Remotion frames with FFmpeg.`);
const ffmpeg = spawnSync('ffmpeg', [
  '-v', 'error', '-framerate', '60', '-start_number', first[1], '-i', pattern,
  '-vf', 'scale=out_color_matrix=bt709', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
  '-crf', preview ? '18' : '15', '-colorspace', 'bt709', '-color_trc', 'bt709',
  '-color_primaries', 'bt709', '-movflags', '+faststart', encoded,
], {stdio: 'inherit'});
if (ffmpeg.status !== 0) throw ffmpeg.error ?? new Error(`FFmpeg exited with status ${ffmpeg.status}.`);
renameSync(encoded, output);

for (const name of frames) unlinkSync(join(staging, name));
unlinkSync(log);
rmdirSync(staging);
console.log(relative(process.cwd(), output));
