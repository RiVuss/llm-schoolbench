"""Summarize comparable pilot runs and Ollama memory placement."""
import json
import statistics
from pathlib import Path

BASE = Path('results')
MODELS = ('omni-preview', 'omni-max', 'bielik-4.5b', 'bielik-11b')
reference = None
for model in MODELS:
    folder = BASE / f'four-model-pilot-{model}-n30-seed42'
    answers = folder / 'answers.jsonl'
    if not answers.exists():
        print(f'{model}: brak wynikow')
        continue
    rows = [json.loads(s) for s in answers.open(encoding='utf-8')]
    indexes = {r['index'] for r in rows}
    if len(indexes) != len(rows):
        raise ValueError(f'{model}: duplicate indexes')
    if reference is None and len(rows) == 30:
        reference = indexes
    if reference is not None and len(rows) == 30 and indexes != reference:
        raise ValueError(f'{model}: sample differs')
    hardware_path = folder / 'hardware.json'
    hardware = json.loads(hardware_path.read_text(encoding='utf-8')) if hardware_path.exists() else {}
    models = hardware.get('ollama_models', [])
    placement = None
    if len(models) == 1 and models[0].get('size'):
        placement = round(100 * models[0].get('size_vram', 0) / models[0]['size'], 1)
    times = [r['seconds'] for r in rows]
    print(json.dumps({'model': model, 'count': len(rows), 'valid': sum(r['status'] == 'valid' for r in rows),
                      'correct': sum(r['correct'] for r in rows), 'median_seconds': round(statistics.median(times), 3),
                      'mean_seconds': round(statistics.mean(times), 3),
                      'estimated_18821_hours': round(statistics.mean(times)*18821/3600, 2),
                      'gpu_memory_share_percent': placement,
                      'load_and_warmup_seconds': hardware.get('server_load_and_warmup_seconds')}, ensure_ascii=False))
