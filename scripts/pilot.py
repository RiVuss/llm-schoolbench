"""Small, repeatable local LLMzSzL pilot; results contain no question text."""
import argparse
import json
import random
import statistics
import time
import urllib.request
from pathlib import Path

DATA = Path('data/llmzszl-test.jsonl')
BASAL = 'http://127.0.0.1:18080/v1/systemone'
OLLAMA = 'http://127.0.0.1:11434/api/generate'
GEMMA = 'hf.co/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive:Q6_K_P'

def post(url, data):
    req = urllib.request.Request(url, json.dumps(data, ensure_ascii=False).encode(),
                                 {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)

def run(kind, row):
    options = {chr(65+i): x for i, x in enumerate(row['answers'])}
    if kind == 'basal':
        data = {'state': row['question'], 'questions': {'exam': {'type': 'choice',
                'instructions': 'Wybierz jedną poprawną odpowiedź.', 'criteria': options}}}
        start = time.perf_counter()
        response = post(BASAL, data)
        return response['answers']['exam']['choice'], time.perf_counter()-start
    prompt = ('Wybierz jedną poprawną odpowiedź. Odpowiedz wyłącznie literą.\n\n'
              + row['question'] + '\n' + '\n'.join(f'{k}. {v}' for k,v in options.items()))
    data = {'model': GEMMA, 'prompt': prompt, 'stream': False, 'think': False,
            'options': {'temperature': 0, 'num_predict': 8}}
    start = time.perf_counter()
    response = post(OLLAMA, data)
    text = response['response'].strip()
    answer = text[0].upper() if text else ''
    return answer if answer in options else None, time.perf_counter()-start

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['basal', 'gemma'])
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--label', default=None, help='Result filename label')
    args = parser.parse_args()
    rows = [json.loads(line) for line in DATA.open(encoding='utf-8')]
    indexes = random.Random(args.seed).sample(range(len(rows)), args.count)
    # Warm up separately; report only timed subsequent calls.
    run(args.model, rows[indexes[0]])
    results = []
    for index in indexes:
        row = rows[index]
        choice, elapsed = run(args.model, row)
        expected = chr(65 + row['correct_answer_index'])
        result = {'index': index, 'answer': choice, 'expected': expected,
                  'correct': choice == expected, 'seconds': round(elapsed, 4),
                  'type': row['type'], 'subject': row['name']}
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    out = Path('results'); out.mkdir(exist_ok=True)
    path = out / f'pilot-{args.label or args.model}-seed{args.seed}-n{args.count}.json'
    path.write_text(json.dumps({'model': args.model, 'seed': args.seed, 'results': results},
                               ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Correct: {sum(x['correct'] for x in results)}/{len(results)}; "
          f"median: {statistics.median(x['seconds'] for x in results):.2f}s; {path}")

if __name__ == '__main__':
    main()
