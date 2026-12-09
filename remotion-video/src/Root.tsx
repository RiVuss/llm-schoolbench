import {Composition} from 'remotion';
import {ClockFilm} from './ClockFilm';
import {clockCut} from './clock';

export const Root = () => (
  <Composition id="TheClockChangesTheWinner" component={ClockFilm} width={1080} height={1350} fps={60} durationInFrames={clockCut.end} />
);
