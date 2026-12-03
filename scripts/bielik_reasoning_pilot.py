"""Two-stage Bielik reasoning pilot; saves no questions or reasoning text."""
import json
import random
import statistics
import time
import urllib.request
from pathlib import Path

from benchmark import DATA, ROOT, digest

MODEL = 'hf.co/speakleash/Bielik-4.5B-v3.0-Instruct-GGUF:Q8_0'
BASE = 'http://127.0.0.1:11435'
OUT = ROOT / 'results' / 'bielik-4.5b-reasoning-pilot'


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body, ensure_ascii=False).encode('utf-8'),
                                 {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def solve(row):
    options = {chr(65+i): x for i, x in enumerate(row['answers'])}
    question = row['question'] + '\n' + '\n'.join(f'{k}. {v}' for k, v in options.items())
    start = time.perf_counter()
    analysis = post('/api/generate', {'model': MODEL, 'prompt': 'Przeanalizuj to pytanie i możliwości odpowiedzi, rozumując krok po kroku.\n\n' + question,
                    'stream': False, 'keep_alive': '10m', 'options': {'temperature': 0, 'num_predict': 512, 'num_ctx': 4096}})
    schema = {'type': 'object', 'properties': {'answer': {'type': 'string', 'enum': list(options)}},
              'required': ['answer'], 'additionalProperties': False}
    response = post('/api/generate', {'model': MODEL, 'prompt': 'Wybierz jedną poprawną odpowiedź.\n\n' + question +
                     '\n\nWcześniejsza analiza:\n' + analysis.get('response', '') + '\n\nPodaj wybraną literę.',
                     'format': schema, 'stream': False, 'keep_alive': '10m',
                     'options': {'temperature': 0, 'num_predict': 64, 'num_ctx': 4096}})
    elapsed = time.perf_counter() - start
    try:
        choice = json.loads(response.get('response', '')).get('answer')
    except (ValueError, AttributeError):
        choice = None
    if choice not in options:
        choice = None
    return {'answer': choice, 'seconds': round(elapsed, 6), 'analysis_tokens': analysis.get('eval_count'),
            'analysis_finish_reason': analysis.get('done_reason'), 'answer_finish_reason': response.get('done_reason')}


def main():
    rows = [json.loads(s) for s in DATA.open(encoding='utf-8')]
    sample100 = sorted(random.Random(42).sample(range(len(rows)), 100))
    indexes = sorted(random.Random(2026).sample(sample100, 10))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'metadata.json').write_text(json.dumps({'model': MODEL, 'dataset_sha256': digest(DATA),
       'selection': '10 random indexes (seed 2026) from sample 100 (seed 42)', 'max_analysis_tokens': 512,
       'max_answer_tokens': 64, 'temperature': 0, 'runtime': BASE, 'method': 'two calls; timed together'}, indent=2), encoding='utf-8')
    print('Ladowanie i rozgrzewanie Bielika...', flush=True)
    solve(rows[indexes[0]])
    placement = urllib.request.urlopen(BASE + '/api/ps', timeout=10).read()
    (OUT / 'hardware.json').write_bytes(placement)
    items = []
    try:
        with (OUT / 'answers.jsonl').open('w', encoding='utf-8', buffering=1) as f:
            for index in indexes:
                item = solve(rows[index])
                item['index'] = index
                item['expected'] = chr(65 + rows[index]['correct_answer_index'])
                item['correct'] = item['answer'] == item['expected']
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
                items.append(item)
                print(f"{len(items)}/10: {item['seconds']:.1f}s, analiza {item['analysis_tokens']} tokenow", flush=True)
        print(f"Mediana {statistics.median(x['seconds'] for x in items):.1f}s, srednia {statistics.mean(x['seconds'] for x in items):.1f}s", flush=True)
    finally:
        post('/api/generate', {'model': MODEL, 'keep_alive': 0})


if __name__ == '__main__':
    main()
