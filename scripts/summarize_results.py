"""Validate complete LLMzSzL runs and export shareable aggregate metrics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_SHA256 = 'd4d77f93cbee2c4022ccc2e1f04c248793e779d814d38ac77f00516a86ffd232'
RUNS = {
    'basal-11b-choice-v2': ('basal 2.0 max 11B', 'Q5_K_M', 'decision, option keys hidden'),
    'basal-4.5b-choice-v2': ('basal 2.0 4.5B', 'Q5_K_M', 'decision, option keys hidden'),
    'basal-4.5b-full': ('basal 2.0 4.5B', 'Q5_K_M', 'earlier run, option keys shown'),
    'gemma-12b-fast': ('Gemma 4 12B', 'Q4', 'thinking off, Ollama'),
    'gemma-e4b-fast': ('Gemma 4 E4B', 'Q4', 'thinking off, Ollama'),
    'gemma-e4b-think512-full': ('Gemma 4 E4B', 'Q4', 'reasoning budget 512, llama.cpp'),
    'four-model-full-omni-preview': ('basal-omni 2.0 mini preview', 'Q6_K', 'experimental one-way GGUF'),
    'four-model-full-omni-max': ('basal-omni 1.0 max', 'Q6_K', 'decision'),
    'four-model-full-bielik-4.5b': ('Bielik 4.5B v3.0', 'Q8_0', 'structured generation'),
    'four-model-full-bielik-11b': ('Bielik 11B v3.2', 'Q4_K_M', 'structured generation'),
    'bielik-one-full': ('Bielik-One 4B r1', 'Q4_K_M', 'community GGUF, decision tokens'),
}

def summarize(run_dir, dataset):
    meta = json.loads((run_dir / 'metadata.json').read_text(encoding='utf-8'))
    if meta.get('dataset_sha256') != DATASET_SHA256:
        raise ValueError(f'{run_dir}: unexpected dataset checksum')
    rows = [json.loads(line) for line in (run_dir / 'answers.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    seen = set()
    correct = valid = 0
    seconds = 0.0
    for row in rows:
        index = row['index']
        if not isinstance(index, int) or index < 0 or index >= len(dataset) or index in seen:
            raise ValueError(f'{run_dir}: invalid or duplicate index {index}')
        seen.add(index)
        expected = chr(65 + dataset[index]['correct_answer_index'])
        if row.get('expected') != expected:
            raise ValueError(f'{run_dir}: expected answer mismatch for index {index}')
        answer = row.get('answer')
        if row.get('correct') != (answer == expected):
            raise ValueError(f'{run_dir}: correctness mismatch for index {index}')
        correct += answer == expected
        valid += answer in [chr(65+i) for i in range(len(dataset[index]['answers']))]
        if not isinstance(row.get('seconds'), (int, float)) or row['seconds'] < 0:
            raise ValueError(f'{run_dir}: invalid elapsed time for index {index}')
        seconds += row['seconds']
    if len(seen) != len(dataset):
        raise ValueError(f'{run_dir}: incomplete run ({len(seen)}/{len(dataset)})')
    name, quant, mode = RUNS[run_dir.name]
    return {'run':run_dir.name,'model':name,'quantization':quant,'mode':mode,'questions':len(rows),
            'correct':correct,'valid':valid,'accuracy':round(correct/len(rows),8),
            'total_response_seconds':round(seconds,3),'mean_response_seconds':round(seconds/len(rows),6)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data'/'llmzszl-test.jsonl')
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--output', type=Path, default=ROOT/'results'/'historical-model-summary.csv')
    args = parser.parse_args()
    if hashlib.sha256(args.data.read_bytes()).hexdigest() != DATASET_SHA256:
        raise ValueError('Dataset checksum does not match the recorded experiment')
    dataset = [json.loads(line) for line in args.data.read_text(encoding='utf-8').splitlines() if line.strip()]
    summaries = [summarize(args.results / run, dataset) for run in RUNS]
    summaries.sort(key=lambda row: row['accuracy'], reverse=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    print(f'Validated {len(summaries)} full runs and {len(dataset)} questions; wrote {args.output}')

if __name__ == '__main__':
    main()
