"""Resumable, single-request-at-a-time evaluation of basal on LLMzSzL."""
import argparse
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data' / 'llmzszl-test.jsonl'
CONFIG = ROOT / 'local' / 'configs' / 'basal-config'
OUT = ROOT / 'results' / 'basal-4.5b-full'
MODEL = 'hf.co/Remek/basal-2.0-4.5B-GGUF:Q5_K_M'
URL = 'http://127.0.0.1:18080'
INSTRUCTION = 'Wybierz jedną poprawną odpowiedź.'


def request(path, payload=None, timeout=180, base=URL):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(base + path, data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def payload(row, hide_keys=False):
    return {'state': row['question'], 'questions': {'exam': {'type': 'choice',
            'instructions': INSTRUCTION,
            **({'option_keys': 'hide'} if hide_keys else {}),
            'criteria': {chr(65+i): answer for i, answer in enumerate(row['answers'])}}}}


def read_results(path):
    if not path.exists():
        return {}
    results = {}
    with path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid result line {line_no}; repair before resuming') from exc
            if row['index'] in results:
                raise ValueError(f"Duplicate result index {row['index']}")
            results[row['index']] = row
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None, help='Limit to first N questions for a smoke test')
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--variant', choices=['basal-4.5b', 'basal-11b'], default='basal-4.5b')
    parser.add_argument('--hide-keys', action='store_true')
    args = parser.parse_args()
    global CONFIG, MODEL
    if args.variant == 'basal-11b':
        CONFIG = ROOT / 'local' / 'configs' / 'basal-max-config'
        MODEL = 'hf.co/Remek/basal-2.0-max-GGUF:Q5_K_M'
    if args.hide_keys:
        original_payload = payload
        def experiment_payload(row):
            return original_payload(row, hide_keys=True)
    else:
        experiment_payload = payload
    rows = [json.loads(line) for line in DATA.open(encoding='utf-8')]
    for i, row in enumerate(rows):
        if not (2 <= len(row['answers']) <= 20 and 0 <= row['correct_answer_index'] < len(row['answers'])):
            raise ValueError(f'Unsupported question at index {i}')
    target = rows if args.limit is None else rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / 'answers.jsonl'
    meta_path = args.output / 'metadata.json'
    metadata = {'dataset_sha256': digest(DATA), 'dataset_count': len(rows), 'target_count': len(target),
                'model': MODEL, 'config_sha256': {p.name: digest(p) for p in sorted(CONFIG.glob('*.json'))},
                'instruction': INSTRUCTION, 'engine': 'basal-serve 2.8.1 / Ollama',
                'order': 'original dataset order', 'concurrency': 1, 'warmup': 1,
                'timing': 'client wall time, excludes model loading and warmup',
                'note': 'Local timings depend on system load; no question text stored.',
                'option_keys': 'hide' if args.hide_keys else 'show'}
    if meta_path.exists():
        if json.loads(meta_path.read_text(encoding='utf-8')) != metadata:
            raise ValueError('Existing metadata differs; choose another output directory')
    else:
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    results = read_results(result_path)
    print(f"{args.variant}: zapisano {len(results)}/{len(target)}; uruchamianie modelu...", flush=True)
    if any(i < 0 or i >= len(target) for i in results):
        raise ValueError('Existing result index outside target')
    server = ROOT / '.venv' / 'Scripts' / 'basal-serve.exe'
    with socket.socket() as probe:
        try:
            probe.bind(('127.0.0.1', 18080))
        except OSError as exc:
            raise RuntimeError('Port 18080 is occupied; stop the other server first') from exc
    proc = subprocess.Popen([str(server), '--model', str(CONFIG), '--mode', 'ollama',
                             '--ollama-model', MODEL, '--port', '18080'], cwd=ROOT)
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError(f'basal-serve exited ({proc.returncode})')
            try:
                health = request('/health', timeout=2)
                if health.get('status') == 'ok':
                    break
            except (OSError, ValueError):
                time.sleep(1)
        else:
            raise TimeoutError('basal-serve did not start')
        print('Serwer gotowy. Ladowanie i rozgrzewanie modelu: to moze potrwac kilka minut...', flush=True)
        request('/v1/systemone', experiment_payload(target[0]), timeout=600)
        print('Model gotowy. Rozpoczynam odpowiedzi na pytania.', flush=True)
        with result_path.open('a', encoding='utf-8', buffering=1) as output:
            for index, row in enumerate(target):
                if index in results:
                    continue
                for attempt in range(3):
                    try:
                        start = time.perf_counter()
                        response = request('/v1/systemone', experiment_payload(row))
                        elapsed = time.perf_counter() - start
                        answer = response['answers']['exam']
                        choice = answer['choice']
                        if choice not in experiment_payload(row)['questions']['exam']['criteria']:
                            raise ValueError(f'Unexpected answer {choice!r}')
                        break
                    except (OSError, ValueError, KeyError) as exc:
                        if attempt == 2:
                            raise RuntimeError(f'Question {index} failed after 3 attempts') from exc
                        time.sleep(2 ** attempt)
                expected = chr(65 + row['correct_answer_index'])
                item = {'index': index, 'answer': choice, 'expected': expected, 'correct': choice == expected,
                        'seconds': round(elapsed, 6), 'confidence': answer.get('confidence'),
                        'type': row['type'], 'subject': row['name']}
                output.write(json.dumps(item, ensure_ascii=False) + '\n')
                results[index] = item
                if len(results) % 100 == 0 or len(results) == len(target):
                    print(f"{datetime.now(timezone.utc).isoformat()} {len(results)}/{len(target)} "
                          f"correct={sum(x['correct'] for x in results.values())} "
                          f"median_s={statistics.median(x['seconds'] for x in results.values()):.3f}", flush=True)
        print('Completed.', flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        subprocess.run(['ollama', 'stop', MODEL], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


if __name__ == '__main__':
    main()
