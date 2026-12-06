"""Run Gemma GGUF with a llama.cpp reasoning budget and resumable results."""
import argparse
import json
import random
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from benchmark import DATA, ROOT, digest, read_results

SERVER = Path(r'H:\VizIdeas-tools\llama-b12894\llama-server.exe')
MODELS = {
    'qwen3-8b': Path(r'C:\Users\user1\.ollama\models\blobs\sha256-a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f'),
    '12b': Path(r'H:\OllamaModels\blobs\sha256-bb722270d54346adc198f213851dbe0207e87c3ecf2a0aff4d92262726215391'),
}
BASE = 'http://127.0.0.1:18081'
PROMPT = 'Wybierz jednÄ… poprawnÄ… odpowiedĹş. W odpowiedzi koĹ„cowej podaj tylko jej literÄ™.'


def http(path, body=None, timeout=600):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8')
    request = urllib.request.Request(BASE + path, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--budget', type=int, default=256)
    parser.add_argument('--sample', type=int, default=10, help='Random sample size; 0 means the full dataset')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.budget < 0 or args.sample < 0:
        parser.error('budget and sample must be non-negative')
    rows = [json.loads(line) for line in DATA.open(encoding='utf-8')]
    if args.sample > len(rows):
        parser.error('sample exceeds dataset size')
    indexes = sorted(random.Random(args.seed).sample(range(len(rows)), args.sample)) if args.sample else list(range(len(rows)))
    args.output.mkdir(parents=True, exist_ok=True)
    meta = {'dataset_sha256': digest(DATA), 'model': args.model, 'model_blob': MODELS[args.model].name,
            'server': 'llama.cpp b12894 CUDA 12.4', 'reasoning_budget': args.budget,
            'max_total_tokens': args.budget + 256, 'context': 4096, 'temperature': 0,
            'sampling': 'sorted Python random.sample indexes' if args.sample else 'dataset order',
            'seed': args.seed, 'target_count': len(indexes), 'prompt': PROMPT,
            'schema': 'JSON object with answer enum', 'concurrency': 1}
    metadata_path = args.output / 'metadata.json'
    if metadata_path.exists() and json.loads(metadata_path.read_text(encoding='utf-8')) != meta:
        raise ValueError('Metadata mismatch: select a new output directory')
    if not metadata_path.exists():
        metadata_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    out = args.output / 'answers.jsonl'
    done = read_results(out)
    if not set(done).issubset(indexes):
        raise ValueError('Saved indexes do not match selected sample')
    with socket.socket() as sock:
        try:
            sock.bind(('127.0.0.1', 18081))
        except OSError as exc:
            raise RuntimeError('Port 18081 is occupied') from exc
    cmd = [str(SERVER), '--model', str(MODELS[args.model]), '--host', '127.0.0.1', '--port', '18081',
           '--ctx-size', '4096', '--n-gpu-layers', '99', '--jinja', '--reasoning-budget', str(args.budget),
           '--reasoning-format', 'deepseek', '--parallel', '1']
    print(f"Qwen {args.model}: {len(done)}/{len(indexes)} zapisanych; ladowanie modelu...", flush=True)
    with (args.output / 'server.log').open('a', encoding='utf-8') as log:
        server = subprocess.Popen(cmd, cwd=SERVER.parent, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(300):
                if server.poll() is not None:
                    raise RuntimeError(f'llama-server exited {server.returncode}; see server.log')
                try:
                    if http('/health', timeout=2).get('status') == 'ok':
                        break
                except (OSError, ValueError):
                    time.sleep(1)
            else:
                raise TimeoutError('llama-server did not become ready')

            def ask(row):
                options = '\n'.join(f'{chr(65+i)}. {text}' for i, text in enumerate(row['answers']))
                schema = {'type': 'object', 'properties': {'answer': {'type': 'string',
                          'enum': [chr(65+i) for i in range(len(row['answers']))]}},
                          'required': ['answer'], 'additionalProperties': False}
                body = {'messages': [{'role': 'user', 'content': PROMPT+'\n\n'+row['question']+'\n'+options}],
                        'temperature': 0, 'max_tokens': args.budget+256, 'stream': False,
                        'chat_template_kwargs': {'enable_thinking': args.budget > 0},
                        'response_format': {'type': 'json_object', 'schema': schema}}
                start = time.perf_counter()
                result = http('/v1/chat/completions', body)
                return result, time.perf_counter()-start

            ask(rows[indexes[0]])
            print('Model gotowy. Rozpoczynam pomiar.', flush=True)
            with out.open('a', encoding='utf-8', buffering=1) as output:
                for index in indexes:
                    if index in done:
                        continue
                    row = rows[index]
                    result, elapsed = ask(row)
                    answer = result['choices'][0]
                    message = answer['message']
                    try:
                        choice = json.loads(message.get('content') or '{}').get('answer')
                    except (ValueError, AttributeError):
                        choice = None
                    if choice not in [chr(65+i) for i in range(len(row['answers']))]:
                        choice = None
                    expected = chr(65 + row['correct_answer_index'])
                    item = {'index': index, 'answer': choice, 'expected': expected, 'correct': choice == expected,
                            'status': 'valid' if choice else ('truncated' if answer.get('finish_reason') == 'length' else 'invalid'),
                            'seconds': round(elapsed, 6), 'completion_tokens': result.get('usage', {}).get('completion_tokens'),
                            'reasoning_present': bool(message.get('reasoning_content')), 'finish_reason': answer.get('finish_reason'),
                            'type': row['type'], 'subject': row['name']}
                    output.write(json.dumps(item, ensure_ascii=False) + '\n')
                    done[index] = item
                    if (len(done) <= 100 and len(done) % 10 == 0) or len(done) % 100 == 0 or len(done) == len(indexes):
                        print(f"{args.model}: {len(done)}/{len(indexes)}, poprawne {sum(x['correct'] for x in done.values())}, "
                              f"mediana {statistics.median(x['seconds'] for x in done.values()):.1f}s", flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == '__main__':
    main()

