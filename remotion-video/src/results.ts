import benchmark from '../../reports/benchmark.json';

export const questionCount = benchmark.dataset.questions;
export const score = (correct: number, questions: number) => correct / questions * 100;
export const asAccuracy = (accuracy: number) => `${accuracy.toFixed(1)}%`;
export const integer = (value: number) => Math.round(value).toLocaleString('en-US');
export const asTime = (ms: number) => `${integer(ms)} ms`;
export const lunaAccuracy = score(benchmark.cloud.correct, benchmark.cloud.questions);
