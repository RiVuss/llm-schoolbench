"""Resumable Bielik-One GGUF experiment; single-token decision logits via llama.cpp."""
import argparse
import json
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from benchmark import DATA, ROOT, digest, read_results

SERVER = Path(r'H:\VizIdeas-tools\llama-b12894\llama-server.exe')
MODEL = Path(r'H:\OllamaModels\blobs\sha256-c3e008096b7451b4f45f51e0736cf90e9aeac449a50c4c45ed9394de17b62ac6')
URL = 'http://127.0.0.1:18081'
SYSTEM = 'You are a decision model. Read the state and the question, then answer with the letter of the single best option. Use only the information in the state.'
INSTRUCTION = 'Wybierz jedną poprawną odpowiedź.'

def request(path, data=None, timeout=300):
    body = None if data is None else json.dumps(data, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(URL + path, body, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)

def ask(row):
    count = len(row['answers'])
    options = '\n'.join(f'{chr(65+i)}. {chr(65+i)}: {answer}' for i, answer in enumerate(row['answers']))
    content = f"State:\n{row['question']}\n\nQuestion: {INSTRUCTION}\n\nOptions:\n{options}"
    user = content + '\n\nRead the input again:\n' + content + '\n\nAnswer with the letter of the correct option.'
    prompt = request('/apply-template', {'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]})['prompt']
    result = request('/completion', {'prompt': prompt, 'n_predict': 1, 'temperature': 0, 'top_k': 0,
        'top_p': 1, 'min_p': 0, 'repeat_penalty': 1, 'logit_bias': [[248320+i, 100] for i in range(count)],
        'return_tokens': True, 'cache_prompt': False})
    if result.get('truncated'):
        raise ValueError('Prompt exceeded context window; refusing to save a truncated result')
    tokens = result.get('tokens', [])
    if len(tokens) != 1 or tokens[0] not in range(248320, 248320 + count):
        raise ValueError(f'Unexpected decision tokens: {tokens}')
    return chr(65 + tokens[0] - 248320), tokens[0]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='Test first two and all questions with more than four options')
    args = parser.parse_args()
    rows = [json.loads(line) for line in DATA.open(encoding='utf-8')]
    indexes = sorted(set([0, 1] + [i for i, row in enumerate(rows) if len(row['answers']) > 4])) if args.smoke else list(range(len(rows)))
    if any(not (2 <= len(rows[i]['answers']) <= 6) for i in indexes):
        raise ValueError('Unsupported number of options')
    out = ROOT / 'results' / ('bielik-one-smoke' if args.smoke else 'bielik-one-full')
    out.mkdir(parents=True, exist_ok=True)
    metadata = {'model': 'jglowa/Bielik-One-4B-r1-GGUF:Q4_K_M', 'model_sha256': MODEL.name.removeprefix('sha256-'),
        'dataset_sha256': digest(DATA), 'target_count': len(indexes), 'engine': 'llama.cpp b12894',
        'context': 4096, 'decision_token_ids': [248320, 248321, 248322, 248323, 248324, 248325],
        'prompt': 'Bielik-One letter format with read_twice; llama.cpp chat template',
        'instruction': INSTRUCTION, 'concurrency': 1, 'warmup': 1, 'cache_prompt': False,
        'timing': 'client wall time after warmup, excludes model loading',
        'note': 'Community GGUF conversion; local decision-token method has not been validated against official vLLM.'}
    meta = out / 'metadata.json'
    if meta.exists() and json.loads(meta.read_text(encoding='utf-8')) != metadata:
        raise ValueError('Existing metadata differs; choose another output directory')
    meta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    path = out / 'answers.jsonl'
    saved = read_results(path)
    if not set(saved).issubset(indexes):
        raise ValueError('Saved indexes do not match target')
    print(f'Bielik-One: zapisano {len(saved)}/{len(indexes)}', flush=True)
    if len(saved) == len(indexes):
        return
    if not SERVER.is_file() or not MODEL.is_file():
        raise FileNotFoundError('Brak llama-server lub pliku modelu na H:')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 18081))
    with (out / 'server.log').open('a', encoding='utf-8') as log:
        server = subprocess.Popen([str(SERVER), '--model', str(MODEL), '--host', '127.0.0.1', '--port', '18081',
            '--ctx-size', '4096', '--n-gpu-layers', '99', '--jinja', '--parallel', '1'], stdout=log, stderr=subprocess.STDOUT)
        try:
            print('Bielik-One: uruchamianie i rozgrzewanie modelu...', flush=True)
            for _ in range(300):
                if server.poll() is not None:
                    raise RuntimeError(f'llama-server exited {server.returncode}; see {out / "server.log"}')
                try:
                    if request('/health', timeout=2).get('status') == 'ok':
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError('llama-server did not become ready')
            ask(rows[indexes[0]])
            with path.open('a', encoding='utf-8', buffering=1) as f:
                for index in indexes:
                    if index in saved:
                        continue
                    start = time.perf_counter()
                    answer, token = ask(rows[index])
                    seconds = time.perf_counter() - start
                    expected = chr(65 + rows[index]['correct_answer_index'])
                    item = {'index': index, 'answer': answer, 'expected': expected, 'correct': answer == expected,
                            'status': 'valid', 'token': token, 'seconds': round(seconds, 6)}
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
                    saved[index] = item
                    n = len(saved)
                    if (n <= 100 and n % 10 == 0) or n % 100 == 0 or n == len(indexes):
                        print(f"Bielik-One: {n}/{len(indexes)}, mediana {statistics.median(r['seconds'] for r in saved.values()):.3f}s", flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()

if __name__ == '__main__':
    main()
