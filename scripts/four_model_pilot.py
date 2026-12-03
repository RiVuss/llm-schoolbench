"""Compare four local models on the same randomly sampled exam questions."""
import argparse
import json
import os
import random
import socket
import statistics
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from benchmark import DATA, ROOT, digest, read_results

OLLAMA = 'http://127.0.0.1:11435'
SPECS = {
    'omni-preview': {'model': 'hf.co/Remek/basal-omni-2.0-mini-preview-GGUF:Q6_K', 'config': 'local/configs/omni-preview-config', 'kind': 'decision'},
    'omni-max': {'model': 'hf.co/Remek/basal-omni-1.0-max-GGUF:Q6_K', 'config': 'local/configs/omni-max-config', 'kind': 'decision'},
    'bielik-4.5b': {'model': 'hf.co/speakleash/Bielik-4.5B-v3.0-Instruct-GGUF:Q8_0', 'kind': 'generate'},
    'bielik-11b': {'model': 'hf.co/speakleash/Bielik-11B-v3.2-Instruct-GGUF:Q4_K_M', 'kind': 'generate'},
}
PROMPT = 'Wybierz jedną poprawną odpowiedź. W odpowiedzi końcowej podaj tylko jej literę.'


def req(url, data=None, timeout=600):
    content = None if data is None else json.dumps(data, ensure_ascii=False).encode('utf-8')
    request = urllib.request.Request(url, data=content, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=SPECS)
    parser.add_argument('--sample', type=int, default=30, help='Number of questions; 0 means the full dataset')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    spec = SPECS[args.variant]
    rows = [json.loads(s) for s in DATA.open(encoding='utf-8')]
    if args.sample < 0 or args.sample > len(rows):
        parser.error('sample must be between 0 and the dataset size')
    indexes = (sorted(random.Random(args.seed).sample(range(len(rows)), args.sample))
               if args.sample else list(range(len(rows))))
    folder_name = (f"four-model-pilot-{args.variant}-n{args.sample}-seed{args.seed}"
                   if args.sample else f"four-model-full-{args.variant}")
    out = ROOT / 'results' / folder_name
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / 'answers.jsonl'
    metadata_path = out / 'metadata.json'
    available = req(OLLAMA + '/api/tags').get('models', [])
    model_info = next((x for x in available if x.get('name') == spec['model']), None)
    if model_info is None:
        raise RuntimeError(f"Model is not present in the H: Ollama instance: {spec['model']}")
    metadata = {'variant': args.variant, 'model': spec['model'], 'kind': spec['kind'], 'sample': args.sample,
                'seed': args.seed, 'dataset_sha256': digest(DATA), 'ollama': OLLAMA,
                'model_digest': model_info.get('digest'),
                'config_sha256': ({p.name: digest(p) for p in (ROOT / spec['config']).iterdir()
                                   if p.is_file()} if spec['kind'] == 'decision' else None),
                'time': 'client wall time after warmup, one request at a time',
                'note': 'Basal preview GGUF is the one-way experimental port; results exclude model loading.'}
    if not args.sample:
        metadata['order'] = 'dataset order'
    if metadata_path.exists() and json.loads(metadata_path.read_text(encoding='utf-8')) != metadata:
        raise ValueError('Metadata mismatch; do not combine different runs')
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    results = read_results(result_path)
    if not set(results).issubset(indexes):
        raise ValueError('Saved indexes do not match sample')
    if len(results) == len(indexes):
        print(f'{args.variant}: wszystkie {len(indexes)} odpowiedzi juz zapisane; pomijam.', flush=True)
        return
    server = None
    log = None
    startup_started = time.perf_counter()
    try:
        if spec['kind'] == 'decision':
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 18080))
            log = (out / 'server.log').open('a', encoding='utf-8')
            server = subprocess.Popen([str(ROOT / '.venv/Scripts/basal-serve.exe'),
                      '--model', str(ROOT / spec['config']), '--mode', 'ollama',
                      '--ollama-url', OLLAMA, '--ollama-model', spec['model'], '--port', '18080'],
                      cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            for _ in range(300):
                if server.poll() is not None:
                    raise RuntimeError(f'basal-serve exited ({server.returncode}); see {out / "server.log"}')
                try:
                    if req('http://127.0.0.1:18080/health', timeout=2).get('status') == 'ok':
                        break
                except (OSError, ValueError):
                    time.sleep(1)
            else:
                raise TimeoutError('basal-serve did not start')

        def ask(row):
            options = {chr(65+i): x for i, x in enumerate(row['answers'])}
            if spec['kind'] == 'decision':
                payload = {'state': row['question'], 'questions': {'exam': {'type': 'choice',
                           'instructions': 'Wybierz jedną poprawną odpowiedź.', 'option_keys': 'hide',
                           'criteria': options}}}
                result = req('http://127.0.0.1:18080/v1/systemone', payload)
                choice = result['answers']['exam']['choice']
                return choice if choice in options else None
            schema = {'type': 'object', 'properties': {'answer': {'type': 'string', 'enum': list(options)}},
                      'required': ['answer'], 'additionalProperties': False}
            text = PROMPT + '\n\n' + row['question'] + '\n' + '\n'.join(f'{k}. {v}' for k,v in options.items())
            result = req(OLLAMA + '/api/generate', {'model': spec['model'], 'prompt': text,
                         'stream': False, 'format': schema, 'keep_alive': '10m',
                         'options': {'temperature': 0, 'num_predict': 64, 'num_ctx': 4096}})
            try:
                choice = json.loads(result.get('response', '')).get('answer')
            except (ValueError, AttributeError):
                choice = None
            return choice if choice in options else None

        print(f'{args.variant}: ladowanie i rozgrzewanie...', flush=True)
        ask(rows[indexes[0]])
        startup_seconds = round(time.perf_counter() - startup_started, 3)
        ps = req(OLLAMA + '/api/ps')
        loaded = [m for m in ps.get('models', []) if m.get('name') == spec['model'] or m.get('model') == spec['model']]
        (out / 'hardware.json').write_text(json.dumps({'captured_utc': datetime.now(timezone.utc).isoformat(),
             'server_load_and_warmup_seconds': startup_seconds,
             'ollama_models': loaded}, ensure_ascii=False, indent=2), encoding='utf-8')
        with result_path.open('a', encoding='utf-8', buffering=1) as f:
            for index in indexes:
                if index in results:
                    continue
                start = time.perf_counter()
                choice = ask(rows[index])
                seconds = time.perf_counter() - start
                expected = chr(65 + rows[index]['correct_answer_index'])
                item = {'index': index, 'answer': choice, 'expected': expected, 'correct': choice == expected,
                        'status': 'valid' if choice else 'invalid', 'seconds': round(seconds, 6)}
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
                results[index] = item
                if (len(results) <= 100 and len(results) % 10 == 0) or len(results) % 100 == 0 or len(results) == len(indexes):
                    print(f"{args.variant}: {len(results)}/{len(indexes)}, mediana {statistics.median(r['seconds'] for r in results.values()):.3f}s", flush=True)
    finally:
        if server:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        if log:
            log.close()
        try:
            req(OLLAMA + '/api/generate', {'model': spec['model'], 'keep_alive': 0}, timeout=30)
        except (OSError, ValueError):
            pass


if __name__ == '__main__':
    main()
