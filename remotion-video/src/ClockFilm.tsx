import type {CSSProperties, ReactNode} from 'react';
import {AbsoluteFill, useCurrentFrame} from 'remotion';
import {absolute, color, Mask, mix, move, reveal} from './design';
import benchmark from '../../reports/benchmark.json';
import {asAccuracy, asTime, integer, lunaAccuracy, questionCount} from './results';
import {
  basalGpuLayers, clockAt, clockCut, clockRuns, finishCueFrames, firstSeconds, flash, flashGpuLayers, handoffs, leaders, maxSeconds, routes,
  timeLabel, times, winner, type ClockRun,
} from './clock';

const margin = 72;
const right = 1080 - margin;
const plotLeft = 142;
const plotTop = 480;
const plotBottom = 936;
const railY = 1055;
const headerRailY = 135;
const cloudRailY = 1143;
const wipeTurn = clockCut.board + 49;
const wipeEnd = wipeTurn + 57;
const wipeY = (frame: number) => frame < wipeTurn
  ? mix(railY, headerRailY, move(frame, clockCut.board, wipeTurn))
  : mix(headerRailY, cloudRailY, move(frame, wipeTurn, wipeEnd));
const revealAboveWipe = (frame: number) => `inset(0 0 ${1350 - wipeY(frame)}px 0)`;
const display: CSSProperties = {fontFamily: 'Bricolage', fontWeight: 700, lineHeight: 0.96, letterSpacing: '-0.052em'};
const small: CSSProperties = {fontSize: 32, color: color.secondary};
const tabular: CSSProperties = {fontVariantNumeric: 'tabular-nums lining-nums'};
const row: CSSProperties = {display: 'flex', justifyContent: 'space-between', alignItems: 'baseline'};
const rule: CSSProperties = {borderTop: `2px solid ${color.rule}`};

const Section = ({y, children, style}: {y: number; children: ReactNode; style?: CSSProperties}) => (
  <div style={{...absolute(margin, y), right: margin, ...style}}>{children}</div>
);

const Header = () => (
  <>
    <Section y={79} style={{...small, ...row}}>
      <span><strong style={{color: color.ink}}>LLM Schoolbench</strong> · {benchmark.dataset.name}</span>
      <span>My RTX 3070 · 8 GB VRAM</span>
    </Section>
    <Section y={headerRailY} style={rule}><span /></Section>
  </>
);

const Hero = ({frame}: {frame: number}) => {
  const leave = move(frame, 173, 226);
  return (
    <AbsoluteFill style={{opacity: 1 - leave, transform: `translateY(${-42 * leave}px)`}}>
      <Section y={239} style={{...display, fontSize: 139}}>
        <Mask height={145} progress={1}><span style={{color: color.blue}}>Fast first.</span></Mask>
        <Mask height={145} progress={reveal(frame, 7, 37)}>Rethink the</Mask>
        <Mask height={148} progress={reveal(frame, 13, 43)}>close calls.</Mask>
      </Section>
      <Section y={894} style={{opacity: reveal(frame, 33, 75) * (1 - move(frame, 151, 185))}}>
        <div style={{fontWeight: 700, fontSize: 46}}>Testing what I can run locally</div>
        <div style={{...small, marginTop: 12}}>{clockRuns.length} local runs · {integer(questionCount)} Polish exam questions</div>
      </Section>
    </AbsoluteFill>
  );
};

const Rail = ({frame}: {frame: number}) => {
  const intoChart = move(frame, 181, 264);
  const revealWidth = reveal(frame, 24, 70);
  return (
    <Section y={intoChart < 1 ? mix(846, railY, intoChart) : wipeY(frame)} style={{height: mix(10, 2, intoChart), background: color.rule}}>
      <div style={{height: '100%', width: `${100 * revealWidth}%`, opacity: 1 - intoChart, background: color.blue}} />
    </Section>
  );
};

const meanMs = (seconds: number) => 1000 * seconds / questionCount;
const percentCorrect = (correct: number) => 100 * correct / questionCount;
const raceLogMin = Math.log10(meanMs(firstSeconds));
const raceLogMax = Math.log10(meanMs(maxSeconds));
const raceAccuracyMax = percentCorrect(14000);
const scaleAt = (progress: number, focus = 0) => {
  const logMin = mix(mix(raceLogMin, 1, progress), Math.log10(50), focus);
  const logMax = mix(mix(raceLogMax, 4, progress), Math.log10(400), focus);
  const accuracyMin = mix(0, mix(25, 65, focus), progress);
  const accuracyMax = mix(raceAccuracyMax, 75, progress);
  return {
    x: (ms: number) => mix(plotLeft, right, (Math.log10(ms) - logMin) / (logMax - logMin)),
    y: (accuracy: number) => mix(plotBottom, plotTop, (accuracy - accuracyMin) / (accuracyMax - accuracyMin)),
  };
};
const raceScale = scaleAt(0);
const raceX = (seconds: number) => raceScale.x(meanMs(seconds));
const raceY = (correct: number) => raceScale.y(percentCorrect(correct));
const firstIndex = times.findIndex((time) => time >= firstSeconds);
const raceSeries = [...clockRuns].reverse().map((run) => {
  const end = times.indexOf(run.totalSeconds);
  if (end === -1) throw new Error(`Missing finish checkpoint for ${run.id}`);
  const path = times.slice(firstIndex, end + 1).map((time, index) =>
    `${index === 0 ? 'M' : 'L'}${raceX(time).toFixed(2)} ${raceY(run.trace.correct[index + firstIndex]).toFixed(2)}`,
  ).join(' ');
  const accent = run.id === flash.id ? color.blue : run.id === winner.id ? color.ink : undefined;
  return {run, path, accent};
}).sort((a, b) => Number(Boolean(a.accent)) - Number(Boolean(b.accent)));

const raceTicks = [[10, '10s'], [60, '1m'], [600, '10m'], [3600, '1h'], [36000, '10h']].map(([seconds, label]) => ({ms: meanMs(Number(seconds)), label}));
const speedTicks = [[10, '10 ms'], [100, '100 ms'], [1000, '1 s'], [10000, '10 s']].map(([ms, label]) => ({ms: Number(ms), label}));
const detailTicks = [50, 200, 400].map((ms) => ({ms, label: `${ms} ms`}));
const axisUnitChange = clockCut.morph + 57;
// The 40% and 60% gridlines are the same observations in either unit system.
const scoreTicks = [
  {percent: 0, visibility: 'race'}, {percent: 20, visibility: 'race'},
  {percent: 30, visibility: 'scatter'}, {percent: 40, visibility: 'both'},
  {percent: 50, visibility: 'scatter'}, {percent: 60, visibility: 'both'},
  {percent: 70, visibility: 'scatter'},
] as const;

const Axes = ({frame, scale, focus}: {frame: number; scale: ReturnType<typeof scaleAt>; focus: number}) => {
  const scatter = frame >= axisUnitChange;
  const originOut = 1 - move(frame, clockCut.morph + 2, clockCut.morph + 19);
  const oldGuides = 1 - move(frame, clockCut.morph + 19, axisUnitChange);
  const newGuides = reveal(frame, axisUnitChange, clockCut.scatter - 1);
  const oldText = 1 - move(frame, axisUnitChange - 23, axisUnitChange - 2);
  const newText = reveal(frame, axisUnitChange + 3, axisUnitChange + 28);
  const labelOpacity = scatter ? newText : oldText;
  return (
    <g fill={color.secondary} fontSize={29}>
      {[...scoreTicks, ...[66, 68, 72, 74].map((percent) => ({percent, visibility: 'detail'}))].map(({percent, visibility}) => {
        const y = scale.y(percent);
        const opacity = percent === 0 ? originOut : visibility === 'both' ? 1 : visibility === 'race' ? oldGuides : visibility === 'detail' ? focus ** 4 : newGuides;
        if (y < plotTop || y > plotBottom + 0.001 || opacity === 0) return null;
        const countLabel = percent === 0 ? '0' : `${(questionCount * percent / 100000).toFixed(1)}k`;
        return (
          <g key={percent} opacity={opacity}>
            <path d={`M${plotLeft} ${y} H${right}`} stroke={color.rule} strokeWidth={2} />
            <text x={plotLeft - 17} y={y + 9} textAnchor="end" opacity={labelOpacity}>{scatter ? percent : countLabel}</text>
          </g>
        );
      })}
      <path d={`M${plotLeft} ${plotTop} V${plotBottom} H${right}`} stroke={color.axis} strokeWidth={2} fill="none" />
      {[
        {ticks: raceTicks, marks: oldGuides, text: oldText},
        {ticks: speedTicks, marks: newGuides, text: newText},
        {ticks: detailTicks, marks: focus ** 4, text: 1},
      ].flatMap(({ticks, marks, text}) => ticks.map(({ms, label}) => {
        const x = scale.x(ms);
        const opacity = label === raceTicks[0].label ? originOut : marks;
        if (x < plotLeft - 0.001 || x > right + 0.001 || opacity === 0) return null;
        return (
          <g key={label} opacity={opacity}>
            <path d={`M${x} ${plotBottom} v10`} stroke={color.axis} strokeWidth={2} />
            <text x={x} y={plotBottom + 40} opacity={text}
              textAnchor={x < plotLeft + 12 ? 'start' : x > right - 12 ? 'end' : 'middle'}>{label}</text>
          </g>
        );
      }))}
      <g opacity={labelOpacity}>
        <text x={margin} y={plotTop - 20}>{scatter ? 'Accuracy (%)' : 'Correct answers'}</text>
        <text x={right} y={plotBottom + 83} textAnchor="end">
          {scatter ? 'Mean time per question · Log scale' : 'Elapsed response time · Log scale'}
        </text>
      </g>
    </g>
  );
};

const rollFrames = 11;
const flashDiamond = 'M0 -10 L10 0 L0 10 L-10 0 Z';
const basalSquare = 'M-8 -8 H8 V8 H-8 Z';
const activeHandoff = (frame: number) => handoffs.find((handoff) =>
  frame >= handoff.frame && frame < handoff.frame + rollFrames);

const Plot = ({frame}: {frame: number}) => {
  const live = clockAt(frame);
  const leader = leaders[live.index];
  const handoff = activeHandoff(frame);
  const turnover = handoff ? move(frame, handoff.frame, handoff.frame + rollFrames) : 1;
  const handoffFinish = handoff && finishCueFrames.get(handoff.leader.id);
  const showHandoffPulse = handoff && handoff.leader.id !== flash.id
    && (handoffFinish === undefined || handoffFinish >= handoff.frame + rollFrames);
  const ringOpacity = 1 - reveal(frame, clockCut.finish + 3, clockCut.finish + 23);
  const cursor = raceX(live.seconds);
  const racePoint = (run: ClockRun) => {
    if (live.seconds >= run.totalSeconds) return {cx: raceX(run.totalSeconds), cy: raceY(run.correct)};
    const before = raceX(times[live.index]);
    const after = raceX(times[live.index + 1]);
    const fraction = Math.max(0, Math.min(1, (cursor - before) / (after - before)));
    const correct = mix(run.trace.correct[live.index], run.trace.correct[live.index + 1], fraction);
    return {cx: cursor, cy: raceY(correct)};
  };
  const pathsOut = move(frame, clockCut.handover, clockCut.handover + 22);
  const progress = move(frame, clockCut.handover + 19, clockCut.scatter - 7);
  const focus = move(frame, clockCut.routing + 28, clockCut.routing + 118);
  const scale = scaleAt(progress, focus);
  const pointScale = scaleAt(1, focus);
  const labels = reveal(frame, clockCut.scatter - 6, clockCut.scatter + 28);
  const flashX = pointScale.x(flash.meanMs);
  const flashY = pointScale.y(flash.accuracy);
  const basalX = pointScale.x(winner.meanMs);
  const basalY = pointScale.y(winner.accuracy);
  return (
    <svg width={1080} height={1350} style={absolute(0, 0)} aria-label="Benchmark race transforms into accuracy versus response time">
      <defs>
        <clipPath id="local-clock-progress"><rect x={plotLeft - 3} y={plotTop - 8} width={cursor - plotLeft + 8} height={plotBottom - plotTop + 16} /></clipPath>
        <clipPath id="model-points"><rect x={plotLeft - 6} y={plotTop - 2} width={right - plotLeft + 12} height={plotBottom - plotTop + 8} /></clipPath>
      </defs>
      <Axes frame={frame} scale={scale} focus={focus} />
      <g clipPath="url(#local-clock-progress)" opacity={1 - pathsOut}>
        {raceSeries.map(({run, path, accent}) => (
          <path key={run.id} d={path} fill="none" stroke={accent ?? color.axis} strokeWidth={accent ? 4.5 : 2}
            opacity={accent ? 1 : 0.3} strokeLinecap="round" />
        ))}
        <path d={`M${cursor} ${plotTop} V${plotBottom}`} stroke={color.ink} opacity={0.39} strokeWidth={2} />
      </g>
      {handoff && handoff.previous.id !== flash.id && (
        <circle {...racePoint(handoff.previous)} r={8} fill={color.paper} stroke={color.ink} strokeWidth={3}
          opacity={ringOpacity * (1 - turnover)} />
      )}
      {leader.id !== flash.id && (leader.id !== winner.id || live.seconds < leader.totalSeconds) && (
        <circle {...racePoint(leader)} r={8} fill={color.paper} stroke={color.ink} strokeWidth={3} opacity={ringOpacity * turnover} />
      )}
      {showHandoffPulse && (
        <circle {...racePoint(handoff.leader)} r={mix(9, 23, turnover)} fill="none"
          stroke={color.ink} strokeWidth={2}
          opacity={0.45 * Math.sin(Math.PI * turnover)} />
      )}
      <g clipPath="url(#model-points)">
        {raceSeries.map(({run, accent}) => {
          if (live.seconds < run.totalSeconds) return null;
          const opacity = accent ? 1 : mix(0.35, 0.7, progress) * (1 - 0.25 * focus);
          const size = mix(4.5, 6, progress);
          const cue = finishCueFrames.get(run.id);
          const glyph = run.id === flash.id ? flashDiamond : run.id === winner.id ? basalSquare : undefined;
          const land = cue === undefined ? 1 : move(frame, cue, cue + 6);
          const settle = cue === undefined ? 1 : move(frame, cue + 6, cue + 17);
          const glyphScale = mix(0.74, 1.18, land) - 0.18 * settle;
          const pulse = cue === undefined ? 1 : reveal(frame, cue, cue + 21);
          return (
            <g key={run.id} opacity={opacity} transform={`translate(${scale.x(run.meanMs)} ${scale.y(run.accuracy)})`}>
              {glyph ? (
                <>
                  {pulse < 1 && <path d={glyph} fill="none" stroke={accent} strokeWidth={2} vectorEffect="non-scaling-stroke"
                    opacity={0.45 * (1 - pulse)} transform={`scale(${mix(1.05, 2.45, pulse)})`} />}
                  <path d={glyph} fill={accent} transform={`scale(${glyphScale})`} />
                </>
              ) : <circle r={size} fill={color.axis} />}
            </g>
          );
        })}
      </g>
      <g opacity={labels} fontSize={30} fontWeight={700}>
        <path d={`M${flashX + 12} ${flashY} h13`} stroke={color.blue} strokeWidth={2} />
        <text x={flashX + 32} y={flashY + 9} fill={color.blue} fontSize={29}
          style={{paintOrder: 'stroke', stroke: color.paper, strokeWidth: 5}}>{flash.label}</text>
        <path d={`M${basalX} ${basalY - 12} v-14`} stroke={color.ink} strokeWidth={2} />
        <text x={basalX} y={basalY - 35} textAnchor="middle" fill={color.ink}>{winner.label}</text>
      </g>
      {routes.map((routed) => {
        const {start} = routed;
        if (frame < start) return null;
        const arrival = move(frame, start, start + 43);
        const tag = reveal(frame, start + 35, start + 60);
        const endX = pointScale.x(routed.meanMs);
        const endY = pointScale.y(routed.accuracy);
        const x = mix(flashX, endX, arrival);
        const y = mix(flashY, endY, arrival) - 24 * Math.sin(Math.PI * arrival);
        const labelY = endY - 31;
        return (
          <g key={routed.id} opacity={reveal(frame, start, start + 21)}>
            <path d={`M${flashX + 13} ${flashY - 9} Q${(flashX + endX) / 2} ${(flashY + endY) / 2 - 33} ${x} ${y}`} stroke={color.blue} strokeWidth={2}
              strokeDasharray="4 5" fill="none" opacity={0.3 * arrival * (1 - move(frame, start + 50, start + 86))} />
            <circle cx={x} cy={y} r={9} fill={color.paper} stroke={color.blue} strokeWidth={3} />
            <g opacity={tag} fill={color.blue}>
              <path d={`M${endX} ${endY - 12} V${labelY + 9}`} stroke={color.blue} strokeWidth={2} />
              <text x={endX} y={labelY} textAnchor="middle" fontSize={26} fontWeight={700}
                style={{paintOrder: 'stroke', stroke: color.paper, strokeWidth: 6}}>{routed.threshold} pp cutoff</text>
            </g>
          </g>
        );
      })}
    </svg>
  );
};

const metricGrid: CSSProperties = {display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) 164px 144px 158px', columnGap: 22, alignItems: 'baseline', ...tabular};
const routingGrid: CSSProperties = {display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) 247px 247px', columnGap: 24, alignItems: 'center', ...tabular};

const routingMetrics: {label: string; value: (route: typeof routes[number]) => string}[] = [
  {label: 'Accuracy', value: (route) => asAccuracy(route.accuracy)},
  {label: 'Mean time', value: (route) => `≈${asTime(route.meanMs)}`},
  {label: 'Sent to Basal', value: (route) => asAccuracy(route.basalCallPct)},
];

const RoutingResults = ({frame, opacity}: {frame: number; opacity: number}) => (
  <>
    <Section y={railY + 22} style={{opacity}}>
      <div style={{...routingGrid, ...small, fontSize: 26, paddingBottom: 8}}>
        <strong style={{color: color.blue}}>Flash → Basal</strong>
        {routes.map(({threshold}) => (
          <span key={threshold} style={{textAlign: 'right'}}>{threshold}-point cutoff</span>
        ))}
      </div>
      {routingMetrics.map(({label, value}) => (
        <div key={label} style={{...routingGrid, ...rule, padding: '5px 0', fontSize: 30}}>
          <span>{label}</span>
          {routes.map((routed) => (
            <strong key={routed.id} style={{textAlign: 'right', whiteSpace: 'nowrap', opacity: reveal(frame, routed.start + 38, routed.start + 65)}}>
              {value(routed)}
            </strong>
          ))}
        </div>
      ))}
    </Section>
  </>
);

const PhaseTitle = ({frame}: {frame: number}) => {
  const shift = axisUnitChange;
  const active = frame < shift ? 'The race.' : frame < clockCut.routing ? 'Accuracy vs. speed' : 'Route close calls.';
  const visibility = (at: number) => frame < at ? 1 - move(frame, at - 24, at - 2) : reveal(frame, at + 3, at + 32);
  const opacity = visibility(shift) * visibility(clockCut.routing);
  return (
    <Section y={191} style={{...display, fontSize: 98, height: 110, overflow: 'hidden'}}>
      <div style={{opacity, transform: `translateY(${14 * (1 - opacity)}px)`}}>{active}</div>
    </Section>
  );
};

const LeaderRoll = ({frame, index, done}: {frame: number; index: number; done: boolean}) => {
  const handoff = activeHandoff(frame);
  const amount = handoff ? move(frame, handoff.frame, handoff.frame + rollFrames) : 1;
  const leader = leaders[index];
  const entries = handoff
    ? [{run: handoff.previous, shift: -amount, opacity: 1 - amount},
       {run: handoff.leader, shift: 1 - amount, opacity: amount}]
    : [{run: leader, shift: 0, opacity: 1}];
  const scoreRun = handoff && amount < 0.5 ? handoff.previous : leader;
  return (
    <div style={{position: 'absolute', top: 0, right: 0, width: 500, textAlign: 'right'}}>
      <div style={{position: 'relative', height: 44, overflow: 'hidden'}}>
        {entries.map(({run, shift, opacity}) => (
          <strong key={run.id} style={{position: 'absolute', right: 0, top: 0, fontSize: 37, lineHeight: '44px',
            color: run.id === flash.id ? color.blue : color.ink, opacity, transform: `translateY(${44 * shift}px)`}}>
            {run.label}
          </strong>
        ))}
      </div>
      <div style={{...small, fontSize: 27, lineHeight: '33px', opacity: handoff ? 0.35 + 0.65 * Math.abs(2 * amount - 1) : 1}}>
        {integer(scoreRun.trace.correct[index])} correct · {done ? 'highest score' : 'leading'}
      </div>
    </div>
  );
};

const ChartNotes = ({frame}: {frame: number}) => {
  const live = clockAt(frame);
  const activeBeat = activeHandoff(frame);
  const tickFrame = frame - frame % 6;
  const finishBeat = [...finishCueFrames.values()].find((cue) => cue > tickFrame && cue <= frame);
  const readoutFrame = Math.max(tickFrame, activeBeat?.frame ?? 0, finishBeat ?? 0);
  const done = frame >= clockCut.finish;
  const raceOut = move(frame, clockCut.handover, clockCut.morph + 20);
  const completed = clockRuns.filter((run) => live.seconds >= run.totalSeconds).length;
  const comparison = reveal(frame, clockCut.scatter - 3, clockCut.scatter + 42);
  const routing = reveal(frame, clockCut.routing + 4, clockCut.routing + 44);
  const baselineOut = move(frame, clockCut.replay - 49, clockCut.replay - 19);
  const routeTable = reveal(frame, clockCut.replay - 15, clockCut.replay + 17);
  const gap = (winner.accuracy - flash.accuracy).toFixed(1);
  return (
    <>
      <Section y={319} style={{...row, ...tabular, opacity: 1 - raceOut}}>
        <div style={{...row, gap: 18}}>
          <strong style={{fontSize: 47, width: 222, whiteSpace: 'nowrap'}}>{timeLabel(done ? live.seconds : clockAt(readoutFrame).seconds)}</strong>
          <span style={small}>benchmark clock</span>
        </div>
        <LeaderRoll frame={frame} index={live.index} done={done} />
      </Section>
      <Section y={319} style={{...small, opacity: comparison * (1 - move(frame, clockCut.routing - 23, clockCut.routing + 1))}}>
        {gap} pp apart · Flash answers about {Math.round(winner.meanMs / flash.meanMs)}× faster
      </Section>
      <Section y={319} style={{...small, fontSize: 31, opacity: routing}}>
        <strong style={{color: color.ink}}>If Flash’s top two scores are close,</strong> let Basal decide.
      </Section>
      <Section y={railY + 40} style={{...row, ...tabular, opacity: 1 - raceOut}}>
        <strong style={{fontSize: 36}}>
          {completed}/{clockRuns.length} runs complete
        </strong>
        <span style={small}>Basal 3.0 Max · {basalGpuLayers.join('/')} layers on GPU</span>
      </Section>
      <Section y={railY + 22} style={{opacity: comparison * (1 - baselineOut)}}>
        <div style={{...metricGrid, ...small, fontSize: 25, paddingBottom: 8}}>
          <span>Standalone results</span>
          <span style={{textAlign: 'right'}}>GPU layers</span>
          <span style={{textAlign: 'right'}}>Accuracy</span><span style={{textAlign: 'right'}}>Mean time</span>
        </div>
        {[winner, flash].map((run) => (
          <div key={run.id} style={{...metricGrid, ...rule, padding: '7px 0', fontSize: 34, fontWeight: 700, color: run.id === flash.id ? color.blue : color.ink}}>
            <span>{run.label}</span>
            <span style={{textAlign: 'right'}}>{(run.id === flash.id ? flashGpuLayers : basalGpuLayers).join('/')}</span>
            <span style={{textAlign: 'right'}}>{asAccuracy(run.accuracy)}</span><span style={{textAlign: 'right'}}>{asTime(run.meanMs)}</span>
          </div>
        ))}
      </Section>
      <RoutingResults frame={frame} opacity={routeTable * (1 - move(frame, clockCut.board - 28, clockCut.board))} />
    </>
  );
};

const DataChapter = ({frame}: {frame: number}) => {
  const enter = reveal(frame, 226, 270);
  const clip = frame >= clockCut.board ? revealAboveWipe(frame) : undefined;
  return (
    <AbsoluteFill style={{opacity: enter, transform: `translateY(${mix(18, 0, enter)}px)`, clipPath: clip}}>
      <PhaseTitle frame={frame} />
      <Plot frame={frame} />
      <ChartNotes frame={frame} />
    </AbsoluteFill>
  );
};

const compactNames: Record<string, string> = {
  'gemma-e4b-think512-full': 'Gemma E4B · 512',
  'gemma-e4b-fast': 'Gemma E4B · think off',
  'four-model-full-omni-preview': 'Omni 2.0 Mini Preview',
  'pplx-decider': 'PPLX Decider v13',
  'evalengine': 'EvalEngine 4B',
  'bespoke-nimble': 'Bespoke Nimble 9B',
};
const tableColumns: CSSProperties = {display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) 62px 72px', columnGap: 10, alignItems: 'baseline'};
const table = [...clockRuns, ...routes].sort((a, b) => b.accuracy - a.accuracy);
const half = Math.ceil(table.length / 2);

export const ResultsBoard = ({frame}: {frame: number}) => {
  const cloud = reveal(frame, wipeEnd - 2, wipeEnd + 28);
  return (
    <>
      <AbsoluteFill style={{clipPath: revealAboveWipe(frame)}}>
        <Section y={201}>
          <div style={{...display, fontSize: 100}}>{table.length} local results</div>
        </Section>
        <Section y={330} style={rule}><span /></Section>
        <Section y={355} style={{display: 'grid', gridTemplateColumns: '1fr 1fr', columnGap: 38, ...tabular}}>
          {[table.slice(0, half), table.slice(half)].map((runs, page) => (
            <div key={page}>
              <div style={{...tableColumns, fontSize: 24, textAlign: 'right', color: color.secondary, whiteSpace: 'nowrap', paddingBottom: 10, borderBottom: `2px solid ${color.axis}`}}>
                <span style={{textAlign: 'left'}}>Ranks {page * half + 1}–{page * half + runs.length}</span><span style={{fontSize: 22}}>Acc. %</span><span>ms</span>
              </div>
              {runs.map((run, i) => {
                const routed = 'threshold' in run;
                const highlight = routed || run.id === flash.id;
                return (
                  <div key={run.id} style={{...tableColumns, borderTop: i > 0 && i % 4 === 0 ? `1px solid ${color.rule}` : '1px solid transparent',
                    height: 43, lineHeight: '42px', boxSizing: 'border-box', textAlign: 'right', fontSize: 28, color: highlight ? color.blue : color.ink}}>
                    <span style={{textAlign: 'left', whiteSpace: 'nowrap', letterSpacing: '-0.024em', fontWeight: highlight ? 700 : 400}}>
                      {compactNames[run.id] ?? run.tableName}
                    </span>
                    <strong>{run.accuracy.toFixed(1)}</strong><span>{routed ? '≈' : ''}{integer(run.meanMs)}</span>
                  </div>
                );
              })}
            </div>
          ))}
        </Section>
      </AbsoluteFill>
      <Section y={cloudRailY} style={{...small, paddingTop: 18, opacity: cloud}}>
        <div style={{...row, color: color.ink, fontWeight: 700}}><span>Cloud reference · GPT-6 Luna</span><span>{asAccuracy(lunaAccuracy)}</span></div>
        <div style={{fontSize: 27, marginTop: 8}}>Batch API · No thinking</div>
      </Section>
    </>
  );
};

export const ClockFilm = () => {
  const frame = useCurrentFrame();
  return (
    <AbsoluteFill style={{background: color.paper, color: color.ink, fontFamily: 'Instrument', overflow: 'hidden'}}>
      <Header />
      {frame < 240 && <Hero frame={frame} />}
      {frame >= 209 && frame < wipeTurn && <DataChapter frame={frame} />}
      {frame >= wipeTurn && <ResultsBoard frame={frame} />}
      <Rail frame={frame} />
    </AbsoluteFill>
  );
};
