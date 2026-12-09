"""Sequential queue for four local non-reasoning model runs. Resumes from answers.jsonl."""
import argparse
import hashlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'llmzszl-test.jsonl'
SERVER = Path(r'H:\VizIdeas-tools\llama-b12894\llama-server.exe')
OLLAMA_URL = 'http://127.0.0.1:11434'
LLAMA_URL = 'http://127.0.0.1:18090'
PROMPT = 'Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a. W odpowiedzi ko\u0144cowej podaj tylko jej liter\u0119.'
QUESTIONS = 18821

MODELS = [
    {
        'id': 'qwen3-8b-fast-corrected',
        'kind': 'ollama',
        'model': 'qwen3:8b',
        'output': 'qwen3-8b-fast-plain-full',
    },
    {
        'id': 'qwen35-4b-fast',
        'kind': 'gguf',
        'model': r'H:\HuggingFace\hub\models--ggml-org--Qwen3.5-4B-GGUF\snapshots\8d43d974efc48399cb58957ad49c8b26bf5a109c\Qwen3.5-4B-Q4_K_M.gguf',
        'output': 'qwen35-4b-fast-plain-full',
    },
    {
        'id': 'ministral3-8b-instruct-fast',
        'kind': 'gguf',
        'model': r'H:\HuggingFace\hub\models--mistralai--Ministral-3-8B-Instruct-2512-GGUF\snapshots\0102285ad796bd99af90f58de616092e5630e970\Ministral-3-8B-Instruct-2512-Q4_K_M.gguf',
        'output': 'ministral3-8b-instruct-fast-plain-full',
    },
    {
        'id': 'qwen35-08b-fast',
        'kind': 'gguf',
        'model': r'H:\HuggingFace\hub\models--lmstudio-community--Qwen3.5-0.8B-GGUF\snapshots\26bab2c9369648924251c0ebb3dae012f5147707\Qwen3.5-0.8B-Q4_K_M.gguf',
        'output': 'qwen35-08b-fast-plain-full',
    },
]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def request(url, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def options_text(row):
    return '\n'.join(f'{chr(65+i)}. {answer}' for i, answer in enumerate(row['answers']))


def parse_choice(text, row):
    match = re.match(r'\s*([A-F])\b', text or '', re.IGNORECASE)
    choice = match.group(1).upper() if match else None
    return choice if choice in [chr(65+i) for i in range(len(row['answers']))] else None


def read_done(path):
    done = {}
    if not path.exists():
        return done
    with path.open(encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            record = json.loads(line)
            if record['index'] in done:
                raise ValueError(f'Duplicate index {record["index"]} in {path} line {line_number}')
            done[record['index']] = record
    if not set(done).issubset(range(QUESTIONS)):
        raise ValueError(f'Unexpected question index in {path}')
    return done


def post_with_retry(url, body):
    last_error = None
    for attempt in range(3):
        try:
            return request(url, body)
        except (OSError, urllib.error.URLError, TimeoutError) as error:
            last_error = error
            if attempt < 2:
                time.sleep(2 ** attempt)
    raise RuntimeError(f'Request failed after retries: {last_error}')


def run_ollama(model, rows, out_dir, metadata, args):
    output = out_dir / 'answers.jsonl'
    done = read_done(output)
    meta_path = out_dir / 'metadata.json'
    if meta_path.exists() and json.loads(meta_path.read_text(encoding='utf-8')) != metadata:
        raise ValueError(f'Metadata differs in {out_dir}. Use a new output directory.')
    if not meta_path.exists():
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{model["id"]}: {len(done)}/{len(rows)} saved; warming Ollama...', flush=True)

    def ask(index, row):
        body = {
            'model': model['model'],
            'prompt': PROMPT + '\n\n' + row['question'] + '\n' + options_text(row),
            'think': False,
            'stream': False,
            'options': {'temperature': 0, 'num_predict': 16, 'num_ctx': 4096},
        }
        start = time.perf_counter()
        result = post_with_retry(OLLAMA_URL + '/api/generate', body)
        elapsed = time.perf_counter() - start
        choice = parse_choice(result.get('response', ''), row)
        return make_record(index, row, choice, elapsed, result.get('done_reason'), result.get('eval_count'))

    if not rows:
        raise ValueError('Dataset is empty')
    ask(0, rows[0])
    print(f'{model["id"]}: model warm; starting measured run.', flush=True)
    with output.open('a', encoding='utf-8', buffering=1) as sink:
        for index, row in enumerate(rows):
            if index in done:
                continue
            item = ask(index, row)
            sink.write(json.dumps(item, ensure_ascii=False) + '\n')
            done[index] = item
            report_progress(model['id'], done, len(rows), args)
    subprocess.run(['ollama', 'stop', model['model']], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def run_gguf(model, rows, out_dir, metadata, args):
    output = out_dir / 'answers.jsonl'
    done = read_done(output)
    meta_path = out_dir / 'metadata.json'
    if meta_path.exists() and json.loads(meta_path.read_text(encoding='utf-8')) != metadata:
        raise ValueError(f'Metadata differs in {out_dir}. Use a new output directory.')
    if not meta_path.exists():
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{model["id"]}: {len(done)}/{len(rows)} saved; loading GGUF...', flush=True)
    with socket.socket() as probe:
        try:
            probe.bind(('127.0.0.1', 18090))
        except OSError as error:
            raise RuntimeError('Port 18090 is occupied. Stop the other llama-server first.') from error
    server_log = (out_dir / 'server.log').open('a', encoding='utf-8')
    command = [str(SERVER), '--model', model['model'], '--host', '127.0.0.1', '--port', '18090',
               '--ctx-size', '4096', '--n-gpu-layers', '99', '--jinja', '--parallel', '1']
    process = subprocess.Popen(command, stdout=server_log, stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            if process.poll() is not None:
                raise RuntimeError(f'{model["id"]}: llama-server exited {process.returncode}; see {out_dir / "server.log"}')
            try:
                if request(LLAMA_URL + '/health', timeout=2).get('status') == 'ok':
                    break
            except (OSError, ValueError, urllib.error.URLError):
                time.sleep(1)
        else:
            raise TimeoutError(f'{model["id"]}: llama-server did not become ready')

        def ask(index, row):
            body = {
                'model': 'local',
                'messages': [{'role': 'user', 'content': PROMPT + '\n\n' + row['question'] + '\n' + options_text(row)}],
                'temperature': 0,
                'max_tokens': 16,
            }
            if model['id'].startswith('qwen35-'):
                body['chat_template_kwargs'] = {'enable_thinking': False}
            start = time.perf_counter()
            result = post_with_retry(LLAMA_URL + '/v1/chat/completions', body)
            elapsed = time.perf_counter() - start
            choice_data = result['choices'][0]
            content = choice_data.get('message', {}).get('content') or ''
            choice = parse_choice(content, row)
            return make_record(index, row, choice, elapsed, choice_data.get('finish_reason'),
                               result.get('usage', {}).get('completion_tokens'))

        if not rows:
            raise ValueError('Dataset is empty')
        ask(0, rows[0])
        print(f'{model["id"]}: model warm; starting measured run.', flush=True)
        with output.open('a', encoding='utf-8', buffering=1) as sink:
            for index, row in enumerate(rows):
                if index in done:
                    continue
                if process.poll() is not None:
                    raise RuntimeError(f'{model["id"]}: llama-server exited {process.returncode}')
                item = ask(index, row)
                sink.write(json.dumps(item, ensure_ascii=False) + '\n')
                done[index] = item
                report_progress(model['id'], done, len(rows), args)
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        server_log.close()


def make_record(index, row, choice, elapsed, finish_reason, generated_tokens):
    valid = choice in [chr(65+i) for i in range(len(row['answers']))]
    expected = chr(65 + row['correct_answer_index'])
    return {
        'index': index,
        'answer': choice if valid else None,
        'expected': expected,
        'correct': valid and choice == expected,
        'status': 'valid' if valid else ('truncated' if finish_reason == 'length' else 'invalid'),
        'seconds': round(elapsed, 6),
        'finish_reason': finish_reason,
        'generated_tokens': generated_tokens,
        'type': row['type'],
        'subject': row['name'],
    }


def report_progress(model, done, target, args):
    if len(done) % 100 == 0 or len(done) == target:
        median = statistics.median(item['seconds'] for item in done.values())
        correct = sum(item['correct'] for item in done.values())
        print(f'{datetime.now().astimezone().isoformat(timespec="seconds")} {model}: '
              f'{len(done)}/{target}; correct={correct}; median={median:.3f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check files and local Ollama service without inference')
    parser.add_argument('--smoke', action='store_true', help='Run 3 questions per model in isolated output folders')
    parser.add_argument('--skip-qwen3', action='store_true', help='Start with Qwen3.5 4B and skip Qwen3 8B')
    args = parser.parse_args()
    rows = [json.loads(line) for line in DATA.open(encoding='utf-8')]
    if len(rows) != QUESTIONS:
        raise ValueError(f'Expected {QUESTIONS} questions, found {len(rows)}')
    if digest(DATA) != 'd4d77f93cbee2c4022ccc2e1f04c248793e779d814d38ac77f00516a86ffd232':
        raise ValueError('Dataset hash differs from the benchmark dataset used in earlier runs')
    if not SERVER.is_file():
        raise FileNotFoundError(SERVER)
    for model in MODELS[1:]:
        path = Path(model['model'])
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    request(OLLAMA_URL + '/api/tags', timeout=5)
    selected_models = MODELS[1:] if args.skip_qwen3 else MODELS
    if args.check:
        print('Dataset, model files, llama.cpp server, and Ollama service are ready.')
        print('Queue: ' + ' -> '.join(model['id'] for model in selected_models))
        return
    target = rows[:3] if args.smoke else rows
    for model in selected_models:
        print(f'=== {model["id"]} ===', flush=True)
        out_name = f'smoke-{model["output"]}' if args.smoke else model['output']
        out_dir = ROOT / 'results' / out_name
        out_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            'dataset_sha256': digest(DATA),
            'dataset_count': QUESTIONS,
            'target_count': len(target),
            'model': model['model'],
            'kind': model['kind'],
            'quantization': 'Q4_K_M' if model['kind'] == 'gguf' else 'Ollama local model',
            'prompt': PROMPT,
            'thinking': False,
            'temperature': 0,
            'max_output_tokens': 16,
            'answer_format': 'single option letter; no JSON schema',
            'runtime': 'Ollama' if model['kind'] == 'ollama' else 'llama.cpp b12894 CUDA, n_gpu_layers=99 requested',
            'concurrency': 1,
            'warmup': 1,
            'timing': 'client wall time after model warmup; excludes model load',
        }
        if model['kind'] == 'ollama':
            run_ollama(model, target, out_dir, metadata, args)
        else:
            run_gguf(model, target, out_dir, metadata, args)
        records = read_done(out_dir / 'answers.jsonl')
        print(f'Finished {model["id"]}: {len(records)}/{len(target)} questions.', flush=True)
    print('QUEUE COMPLETE', flush=True)


if __name__ == '__main__':
    main()
