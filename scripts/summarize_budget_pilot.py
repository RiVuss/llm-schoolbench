"""Summarize paired E4B budget runs once all outputs exist."""
import json
import statistics
from pathlib import Path

base = Path('results')
runs = {}
for budget in (0, 256, 512):
    path = base / f'gemma-e4b-llamacpp-budget{budget}-n100' / 'answers.jsonl'
    rows = [json.loads(line) for line in path.open(encoding='utf-8')]
    runs[budget] = {r['index']: r for r in rows}
    if len(runs[budget]) != 100:
        raise ValueError(f'Incomplete or duplicate results in {path}')
    times = [r['seconds'] for r in rows]
    print(f"budget={budget}: correct={sum(r['correct'] for r in rows)}/100 "
          f"valid={sum(r['status']=='valid' for r in rows)}/100 "
          f"median={statistics.median(times):.2f}s mean={statistics.mean(times):.2f}s")
if any(set(run) != set(runs[0]) for run in runs.values()):
    raise ValueError('Sample indexes differ')
for budget in (256, 512):
    better = sum(not r['correct'] and runs[budget][i]['correct'] for i, r in runs[0].items())
    worse = sum(r['correct'] and not runs[budget][i]['correct'] for i, r in runs[0].items())
    print(f"budget={budget} vs 0: {better} fixed, {worse} newly wrong")
