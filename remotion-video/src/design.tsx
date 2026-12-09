import type {CSSProperties, ReactNode} from 'react';
import {loadFont} from '@remotion/fonts';
import {Easing, interpolate, staticFile} from 'remotion';

export const color = {paper: '#fcfcfa', ink: '#14161d', secondary: '#4f5665', blue: '#2349e3', rule: '#d3d7df', axis: '#707888'};

void Promise.all([
  loadFont({family: 'Bricolage', url: staticFile('fonts/BricolageGrotesque-Bold.ttf'), weight: '700'}),
  loadFont({family: 'Instrument', url: staticFile('fonts/InstrumentSans-Regular.ttf'), weight: '400'}),
  loadFont({family: 'Instrument', url: staticFile('fonts/InstrumentSans-Bold.ttf'), weight: '700'}),
]);

export const reveal = (frame: number, start: number, end: number) => interpolate(frame, [start, end], [0, 1], {
  easing: Easing.bezier(0.22, 1, 0.36, 1), extrapolateLeft: 'clamp', extrapolateRight: 'clamp',
});

export const move = (frame: number, start: number, end: number) => interpolate(frame, [start, end], [0, 1], {
  easing: Easing.bezier(0.65, 0, 0.26, 1), extrapolateLeft: 'clamp', extrapolateRight: 'clamp',
});

export const mix = (a: number, b: number, progress: number) => a + (b - a) * progress;
export const absolute = (left: number, top: number): CSSProperties => ({position: 'absolute', left, top});

export const Mask = ({progress, height, children}: {progress: number; height: number; children: ReactNode}) => (
  <div style={{height, overflow: 'hidden'}}>
    <div style={{translate: `0 ${mix(height, 0, progress)}px`}}>{children}</div>
  </div>
);
