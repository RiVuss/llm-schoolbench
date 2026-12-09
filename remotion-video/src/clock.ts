import snapshot from '../../reports/response-clock.json';
import benchmark from '../../reports/benchmark.json';
import thresholdReport from '../../reports/cascade-fixed-thresholds.json';
import {questionCount, score} from './results';

export const times = snapshot.times;
export const maxSeconds = times[times.length - 1];
export const firstSeconds = 10;

export const clockRuns = benchmark.configurations.filter((run) => !run.configuration.includes('majority vote')).map((record) => {
  const trace = snapshot.runs.find((run) => run.id === record.id);
  if (!trace) throw new Error(`Missing elapsed-time trace for ${record.id}`);
  return {...record, tableName: record.label, accuracy: score(record.correct, record.questions), meanMs: 1000 * record.totalSeconds / record.questions, trace};
});

export type ClockRun = (typeof clockRuns)[number];
const required = (id: string) => {
  const result = clockRuns.find((run) => run.id === id);
  if (!result) throw new Error(`Missing clock run ${id}`);
  return result;
};

export const flash = required('flash');
export const winner = clockRuns[0];
export const flashGpuLayers = thresholdReport.models.flash.gpu_layers;
export const basalGpuLayers = thresholdReport.models.basal.gpu_layers;

const finish = 888;
const handover = finish + 60;
export const clockCut = {
  race: 230, finish, handover, morph: handover + 18, scatter: handover + 147,
  routing: handover + 393, replay: handover + 604, board: handover + 1012, end: 2400,
};
const full = thresholdReport.scopes.full;
if (full.question_count !== questionCount || thresholdReport.dataset.sha256 !== benchmark.dataset.sha256
    || full.baselines.flash.correct !== flash.correct || full.baselines.basal.correct !== required('basal3').correct) {
  throw new Error('Fixed-margin replays must match the standalone benchmark.');
}

export const routes = [20, 50].map((threshold, group) => {
  const variant = full.variants.find((entry) => entry.threshold_pp === threshold && entry.strategy === 'flash-basal');
  if (!variant || variant.question_count !== questionCount) throw new Error(`Missing Flash → Basal replay at ${threshold} pp.`);
  return {
    id: variant.id, threshold, start: clockCut.replay + 78 * group,
    tableName: `Flash → Basal · ${threshold} pp`,
    accuracy: score(variant.correct, questionCount), meanMs: variant.mean_response_ms,
    basalCallPct: 100 * variant.basal_calls / questionCount,
  };
});

export const leaders = times.reduce<ClockRun[]>((history, _, index) => {
  const incumbent = history[index - 1] ?? clockRuns[0];
  const leader = clockRuns.reduce(
    (current, run) => run.trace.correct[index] > current.trace.correct[index] ? run : current,
    incumbent,
  );
  history.push(leader);
  return history;
}, []);

const changes = leaders.flatMap((leader, index) => {
  const previous = leaders[index - 1];
  return previous && previous.id !== leader.id && times[index] > firstSeconds
    ? [{seconds: times[index], previous, leader}] : [];
});

// Integrate a smoothstep so speed eases into and out of each ramp.
const rampArea = (position: number, start: number, end: number) => {
  const width = end - start;
  const t = Math.max(0, Math.min(1, (position - start) / width));
  return width * t ** 3 * (1 - t / 2) + Math.max(0, position - end);
};
const raceStart = clockCut.race + 22;
const travelFrames = clockCut.finish - raceStart;
const startLog = Math.log(firstSeconds);
const endLog = Math.log(maxSeconds);
const slowAnchor = Math.min(changes[0]?.seconds ?? flash.totalSeconds, flash.totalSeconds);
const slowIn = Math.log(slowAnchor * 0.8);
const slowAt = Math.log(slowAnchor);
const slowUntil = Math.log(flash.totalSeconds * 1.03);
const cruiseAt = Math.log(flash.totalSeconds * 1.28);
const logDistance = (position: number) => position - startLog + 3 * (
  rampArea(position, slowIn, slowAt) - rampArea(position, slowUntil, cruiseAt)
);
const raceDistance = logDistance(endLog);
const edgeRamp = 14;
const distanceAt = (frame: number) => {
  const traveled = Math.max(0, Math.min(travelFrames, frame - raceStart));
  return raceDistance * (rampArea(traveled, 0, edgeRamp) - rampArea(traveled, travelFrames - edgeRamp, travelFrames))
    / (travelFrames - edgeRamp);
};

const frameAt = (seconds: number) => {
  const target = logDistance(Math.log(seconds));
  let low = raceStart;
  let high = clockCut.finish;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (distanceAt(middle) < target) low = middle + 1;
    else high = middle;
  }
  return low;
};

export const handoffs = changes.map((change) => ({...change, frame: frameAt(change.seconds)}));
export const finishCueFrames = new Map([flash, winner].map((run) => [run.id, frameAt(run.totalSeconds)]));

const logTimeAt = (frame: number) => {
  if (frame <= raceStart) return startLog;
  if (frame >= clockCut.finish) return endLog;
  const distance = distanceAt(frame);
  let low = startLog;
  let high = endLog;
  for (let step = 0; step < 38; step++) {
    const middle = (low + high) / 2;
    if (logDistance(middle) < distance) low = middle;
    else high = middle;
  }
  return (low + high) / 2;
};

export const clockAt = (frame: number) => {
  const target = Math.min(maxSeconds, Math.exp(logTimeAt(frame)) + 0.00000001);
  const upper = times.findIndex((time) => time > target);
  const index = upper === -1 ? times.length - 1 : Math.max(0, upper - 1);
  return {index, seconds: Math.min(maxSeconds, target), target};
};

export const timeLabel = (seconds: number) => {
  const whole = Math.floor(seconds + 0.000001);
  const hours = Math.floor(whole / 3600);
  const minutes = Math.floor(whole / 60) % 60;
  const secondsRemainder = whole % 60;
  if (hours > 0) return `${hours}h ${String(minutes).padStart(2, '0')}m`;
  if (minutes > 0) return `${minutes}m ${String(secondsRemainder).padStart(2, '0')}s`;
  return `${secondsRemainder}s`;
};
