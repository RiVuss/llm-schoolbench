"""Validate the local runs and publish the aggregate data used by the film."""

import argparse
import csv
import hashlib
from io import StringIO
import itertools
import json
import math
from pathlib import Path
from typing import NamedTuple


REPO = Path(__file__).resolve().parents[2]
REPORTS = REPO / 'reports'
DATASET = REPO / 'data' / 'llmzszl-test.jsonl'
SNAPSHOT = REPORTS / 'benchmark.json'
SUMMARY = REPORTS / 'model-summary.csv'
CASCADE = REPORTS / 'cascade-fixed-thresholds.json'
EXPECTED_QUESTIONS = 18821
DATASET_SHA256 = 'd4d77f93cbee2c4022ccc2e1f04c248793e779d814d38ac77f00516a86ffd232'


class Configuration(NamedTuple):
    id: str
    run: str
    label: str
    quantization: str
    configuration: str
    mode: str = 'decision'


# One complete result per configuration. An updated protocol can supersede an earlier run.
RUNS = (
    Configuration('basal3', 'basal-3-max-q5-native-gpu39-full', 'Basal 3.0 Max', 'Q5_K_M', 'Native two-way, 39/51 GPU layers'),
    Configuration('basal-11b-choice-v2', 'basal-2-max-q5-native-gpu39-full', 'Basal 2.0 Max', 'Q5_K_M', 'Native causal, 39/51 GPU layers'),
    Configuration('four-model-full-omni-max', 'four-model-full-omni-max', 'basal-omni 1.0 Max', 'Q6_K', 'Decision'),
    Configuration('gemma-e4b-think512-full', 'gemma-e4b-think512-full', 'Gemma 4 E4B', 'Q4', 'Reasoning budget 512, llama.cpp', 'generative'),
    Configuration('four-model-full-bielik-11b', 'ollama-gpu-retest/bielik-11b/gpu-46-full', 'Bielik 11B v3.2', 'Q4_K_M', 'Structured generation, 46 GPU layers', 'generative'),
    Configuration('gemma', 'gemma-12b-fast', 'Gemma 4 12B', 'Q4', 'Thinking off, Ollama', 'generative'),
    Configuration('d3', 'd3-mini-q4-full', 'd3-mini', 'Q4_K_M', 'Decision'),
    Configuration('q5-two-way-omni-mini-full', 'basal-omni-2-mini-q5-native-all-gpu-full', 'Basal Omni 2.0 Mini', 'Q5_K_M', 'Native two-way, 43/43 GPU layers'),
    Configuration('q5-two-way-mini-full', 'q5-two-way-mini-full', 'Basal 3.0 Mini', 'Q5_K_M', 'Bidirectional'),
    Configuration('basal-4.5b-choice-v2', 'basal-4.5b-choice-v2', 'Basal 2.0 4.5B', 'Q5_K_M', 'Decision, option keys hidden'),
    Configuration('four-model-full-omni-preview', 'four-model-full-omni-preview', 'basal-omni 2.0 Mini Preview', 'Q6_K', 'Experimental one-way GGUF'),
    Configuration('gemma-e4b-fast', 'gemma-e4b-fast', 'Gemma 4 E4B', 'Q4', 'Thinking off, Ollama', 'generative'),
    Configuration('bielik-one-full', 'bielik-one-full', 'Bielik-One 4B r1', 'Q4_K_M', 'Community GGUF, decision tokens'),
    Configuration('four-model-full-bielik-4.5b', 'four-model-full-bielik-4.5b', 'Bielik 4.5B v3.0', 'Q8_0', 'Structured generation', 'generative'),
    Configuration('qwen3-8b-fast-full', 'qwen3-8b-fast-corrected-full', 'Qwen3 8B', 'Ollama local model', 'Corrected Polish prompt, thinking off', 'generative'),
    Configuration('q5-two-way-nano-full', 'q5-two-way-nano-full', 'basal-omni 2.0 Nano', 'Q5_K_M', 'Bidirectional'),
    Configuration('laya', 'laya-q8-full', 'Laya Multilingual', 'Q8_0', 'Community GGUF, decision'),
    Configuration('qwen35-08b', 'qwen35-08b-fast-plain-full', 'Qwen3.5 0.8B', 'Q4_K_M', 'Plain answer, thinking off', 'generative'),
    Configuration('qwen35-4b', 'qwen35-4b-fast-plain-full', 'Qwen3.5 4B', 'Q4_K_M', 'Plain answer, thinking off', 'generative'),
    Configuration('ministral3-8b', 'ministral3-8b-instruct-fast-plain-full', 'Ministral 3 8B', 'Q4_K_M', 'Instruct 2512, plain answer, thinking off', 'generative'),
    Configuration('jevk5-4b', 'jevk5-4b-v03-q5-full', 'JevK5 4B v0.3', 'Q5_K_M', 'JevK5GGUF choice readout, one pass', 'decision'),
    Configuration('onejev-4b', 'onejev-4b-q4-full', 'OneJev 4B', 'Q4_K_M', 'Community GGUF, qev System One choice probabilities', 'decision'),
    Configuration('d3-mini-vote', 'd3-mini-q4-vote3-full', 'd3-mini', 'Q4_K_M', 'Three option orders, majority vote'),
    Configuration('d3-nano', 'd3.1-nano-bf16-full', 'd3.1-nano', 'BF16', 'Official PyTorch CUDA runtime'),
    Configuration('flash', 'd3-flash-q4-full', 'd3-flash', 'Q4_K_M', 'One option order'),
    Configuration('flash-vote', 'd3-flash-q4-vote3-full', 'd3-flash', 'Q4_K_M', 'Three option orders, majority vote'),
    Configuration('basal3-vote', 'basal-3-max-q5-vote3-full', 'Basal 3.0 Max', 'Q5_K_M', 'Three option orders, majority vote'),
    Configuration('pplx-decider', 'pplx-decider-flash-v13-q4-full', 'PPLX Decider Flash v13', 'Q4_K_M', 'One option order'),
    Configuration('liquid-d1', 'liquid-d1-2b-q4-full', 'Liquid D1 2B', 'Q4_K_M', 'One option order'),
    Configuration('h2o-lightning', 'h2o-lightning-v2-q8-full', 'H2O Lightning v2', 'Q8_0', 'One option order'),
    Configuration('evalengine', 'evalengine-decision-4b-q4-full', 'EvalEngine Decision 4B', 'Q4_K_M', 'One option order'),
    Configuration('clef-flash', 'clef-flash-q4-full', 'Clef Flash', 'Q4_K_M', 'One option order'),
    Configuration('bespoke-nimble', 'bespoke-nimble-9b-v3-q4-full', 'Bespoke Nimble 9B v3', 'Q4_K_M', 'One option order'),
)


def read_json_lines(path):
    with path.open(encoding='utf-8-sig') as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def dataset_key():
    if hashlib.sha256(DATASET.read_bytes()).hexdigest() != DATASET_SHA256:
        raise ValueError("Dataset checksum does not match the recorded experiment")
    key = [chr(65 + question['correct_answer_index']) for question in read_json_lines(DATASET)]
    if len(key) != EXPECTED_QUESTIONS:
        raise ValueError(f'Expected {EXPECTED_QUESTIONS} questions, got {len(key)}')
    return key


def load_run(run_name, key, *, timed):
    run = REPO / "results" / run_name
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8-sig"))
    if metadata.get("dataset_sha256") != DATASET_SHA256:
        raise ValueError(f"{run_name}: dataset checksum mismatch")

    scored = {}
    response_times = [0.0] * len(key)
    for row in read_json_lines(run / "answers.jsonl"):
        index = row["index"]
        if type(index) is not int or index < 0 or index >= len(key) or index in scored:
            raise ValueError(f"{run_name}: invalid or duplicate row index {index}")

        expected = key[index]
        is_correct = row.get("answer") == expected
        if row.get("expected") != expected or row.get("correct") is not is_correct:
            raise ValueError(f"{run_name}: scoring mismatch at index {index}")
        scored[index] = is_correct

        if timed:
            seconds = row.get("seconds")
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"{run_name}: invalid response time at index {index}")
            response_times[index] = seconds

    if len(scored) != len(key):
        raise ValueError(f"{run_name}: expected {len(key)} rows, got {len(scored)}")
    cumulative = list(itertools.accumulate(scored[index] for index in range(len(key))))
    return metadata, cumulative, response_times


def summarize(configuration, key):
    _, cumulative, response_times = load_run(configuration.run, key, timed=True)
    return {
        **configuration._asdict(),
        'questions': len(key),
        'correct': cumulative[-1],
        'totalSeconds': math.fsum(response_times),
    }


def cloud_reference(key):
    run = 'luna6-batch-none'
    metadata, cumulative, _ = load_run(run, key, timed=False)
    summary_path = REPO / 'results' / run / 'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8-sig'))
    if summary['total_dataset'] != len(key) or summary['correct'] != cumulative[-1]:
        raise ValueError('Cloud accuracy differs from the recorded summary')
    return {
        'label': 'GPT-6 Luna',
        'model': metadata['model'],
        'configuration': 'OpenAI Batch API, reasoning disabled',
        'questions': len(key),
        'correct': cumulative[-1],
    }


def summary_csv(snapshot):
    report = json.loads(CASCADE.read_text(encoding='utf-8'))
    scope = report['scopes']['full']
    questions = snapshot['dataset']['questions']
    if report['dataset']['sha256'] != DATASET_SHA256 or scope['question_count'] != questions:
        raise ValueError('Routing results use a different dataset')

    rows = []
    for run in snapshot['configurations']:
        if 'majority vote' in run['configuration']:
            continue
        total = run['totalSeconds']
        rows.append((
            'local', run['id'], run['label'], run['configuration'], run['quantization'],
            questions, run['correct'], 100 * run['correct'] / questions, 1000 * total / questions, total, '',
        ))
    for variant in scope['variants']:
        if variant['strategy'] != 'flash-basal':
            continue
        rows.append((
            'routing_replay', variant['id'], 'Flash to Basal',
            f"{variant['threshold_pp']} percentage-point cutoff", '', questions, variant['correct'],
            variant['accuracy_pct'], variant['mean_response_ms'], variant['response_time_sum_seconds'], variant['basal_call_pct'],
        ))

    rows.sort(key=lambda row: -row[6])
    cloud = snapshot['cloud']
    rows.append((
        'cloud_reference', cloud['model'], cloud['label'], cloud['configuration'], '', questions,
        cloud['correct'], 100 * cloud['correct'] / questions, '', '', '',
    ))
    output = StringIO()
    writer = csv.writer(output, lineterminator='\n')
    writer.writerow((
        'result_type', 'id', 'model', 'configuration', 'quantization', 'questions', 'correct',
        'accuracy_pct', 'mean_response_ms', 'response_time_sum_seconds', 'basal_call_pct',
    ))
    for row in rows:
        writer.writerow(f'{value:.6f}' if isinstance(value, float) else value for value in row)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate the existing reports without writing them')
    args = parser.parse_args()

    key = dataset_key()
    configurations = sorted((summarize(run, key) for run in RUNS), key=lambda row: -row['correct'])
    snapshot = {
        'dataset': {'name': 'LLMzSzŁ', 'questions': len(key), 'sha256': DATASET_SHA256},
        'configurations': configurations,
        'cloud': cloud_reference(key),
    }
    rendered = json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    for path, content in ((SNAPSHOT, rendered), (SUMMARY, summary_csv(snapshot))):
        if args.check:
            if path.read_text(encoding='utf-8') != content:
                raise SystemExit(f'{path.name} differs from the verified records. Run without --check to refresh it.')
        else:
            path.write_text(content, encoding='utf-8', newline='\n')
    print(f'Verified {len(configurations)} configurations and the cloud reference across {len(key):,} questions each.')


if __name__ == '__main__':
    main()
