"""Resumable Ollama evaluation; truncations and invalid answers remain visible."""
import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

from benchmark import DATA, ROOT, digest, read_results

URL = 'http://127.0.0.1:11435/api/generate'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['gemma4:e4b', 'gemma4:12b'], required=True)
    p.add_argument('--thinking', choices=['on', 'off'], required=True)
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--limit', type=int)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rows = [json.loads(line) for line in DATA.open(encoding='utf-8')]
    rows = rows[:a.limit] if a.limit is not None else rows
    a.output.mkdir(parents=True, exist_ok=True)
    meta = {'dataset_sha256': digest(DATA), 'model': a.model, 'think': a.thinking,
            'max_total_output_tokens': a.max_tokens, 'temperature': 0, 'target_count': len(rows),
            'prompt': 'Wybierz jedną poprawną odpowiedź. W odpowiedzi końcowej podaj tylko jej literę.',
            'runtime': 'Ollama http://127.0.0.1:11435', 'concurrency': 1, 'output_format': 'json_schema_answer',
            'order': 'dataset order', 'timing': 'client wall time after warmup'}
    m = a.output / 'metadata.json'
    if m.exists() and json.loads(m.read_text(encoding='utf-8')) != meta:
        raise ValueError('Metadata mismatch: choose a different output directory')
    if not m.exists():
        m.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    output = a.output / 'answers.jsonl'
    done = read_results(output)
    print(f"{a.model}, myslenie {a.thinking}: zapisano {len(done)}/{len(rows)}; uruchamianie modelu...", flush=True)
    def ask(row):
        options = '\n'.join(f'{chr(65+i)}. {text}' for i, text in enumerate(row['answers']))
        letters = [chr(65+i) for i in range(len(row['answers']))]
        schema = {'type': 'object', 'properties': {'answer': {'type': 'string', 'enum': letters}},
                  'required': ['answer'], 'additionalProperties': False}
        body = {'model': a.model, 'prompt': meta['prompt'] + '\n\n' + row['question'] + '\n' + options,
                'think': a.thinking == 'on', 'stream': False,
                'format': schema,
                'options': {'temperature': 0, 'num_predict': a.max_tokens, 'num_ctx': 4096}}
        req = urllib.request.Request(URL, json.dumps(body, ensure_ascii=False).encode(),
                                     {'Content-Type': 'application/json'})
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as response:
            result = json.load(response)
        return result, time.perf_counter() - start
    print('Ladowanie i rozgrzewanie modelu: to moze potrwac kilka minut...', flush=True)
    ask(rows[0])
    print('Model gotowy. Rozpoczynam odpowiedzi na pytania.', flush=True)
    with output.open('a', encoding='utf-8', buffering=1) as f:
        for i, row in enumerate(rows):
            if i in done:
                continue
            result, elapsed = ask(row)
            text = result.get('response', '').strip()
            try:
                choice = json.loads(text).get('answer')
            except (ValueError, AttributeError):
                choice = None
            if choice not in [chr(65+j) for j in range(len(row['answers']))]:
                choice = None
            expected = chr(65 + row['correct_answer_index'])
            item = {'index': i, 'answer': choice, 'expected': expected,
                    'correct': choice == expected, 'seconds': round(elapsed, 6),
                    'status': 'valid' if choice else ('truncated' if result.get('done_reason') == 'length' else 'invalid'),
                    'done_reason': result.get('done_reason'), 'generated_tokens': result.get('eval_count'),
                    'type': row['type'], 'subject': row['name']}
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            if (i + 1) % 100 == 0 or i + 1 == len(rows):
                print(f'{a.model} {a.thinking}: {i+1}/{len(rows)}', flush=True)
    print('Completed.', flush=True)


if __name__ == '__main__':
    main()
