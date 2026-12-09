import argparse
import hashlib
import json
import math
import os
import random
import re
import socket
import statistics
import subprocess
import time
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/llmzszl-test.jsonl"
SERVER = Path(r"H:\VizIdeas-tools\llama-b12894\llama-server.exe")
INSTRUCTIONS = "Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a."
NANO_PYTHON = Path(r"H:\VizIdeas-tools\basal-3.0.3-env\Scripts\python.exe")
NANO_BOOTSTRAP = '''
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
from d3_runtime import D3
from d3_server import serve

model = D3.from_pretrained(str(root), device="cuda:0", batch_size=1)
devices = {str(weight.device) for weight in model.backbone.parameters()}
devices.add(str(model.readout.device))
if devices != {"cuda:0"}:
    raise RuntimeError(f"Unexpected Nano weight placement: {devices}")
print("NANO_PLACEMENT " + json.dumps({
    "device": "cuda:0", "attention_mode": model.attention_mode,
    "dtype": str(next(model.backbone.parameters()).dtype), "kernels": model.kernels,
}), flush=True)
model.warmup()
with serve(model, "127.0.0.1", int(sys.argv[2])) as server:
    server.serve_forever()
'''


def request(port, path, body=None, timeout=120):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def ask(port, row, order=None, *, save_probabilities=False):
    if order is None:
        order = range(len(row["answers"]))
    criteria = {chr(65 + position): row["answers"][original] for position, original in enumerate(order)}
    original_labels = {chr(65 + position): chr(65 + original) for position, original in enumerate(order)}
    payload = {
        "state": row["question"],
        "questions": {
            "exam": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": criteria},
        },
    }
    started = time.perf_counter()
    reply = request(port, "/v1/systemone", payload)
    elapsed = time.perf_counter() - started
    decision = reply["answers"]["exam"]
    displayed = decision["choice"]
    answer = original_labels.get(displayed, displayed)
    expected = chr(65 + row["correct_answer_index"])
    result = {
        "answer": answer,
        "expected": expected,
        "correct": answer == expected,
        "seconds": elapsed,
        "status": "valid" if displayed in criteria else "invalid",
    }
    if save_probabilities:
        result["probabilities"] = remap_probabilities(decision, original_labels)
    return result


def remap_probabilities(decision, original_labels):
    probabilities = decision.get("probabilities")
    if not isinstance(probabilities, dict) or probabilities.keys() != original_labels.keys():
        raise ValueError("System One returned an incomplete choice distribution")
    if not all(
        type(probability) in (float, int) and math.isfinite(probability) and 0 <= probability <= 1
        for probability in probabilities.values()
    ) or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-4):
        raise ValueError("System One returned an invalid choice distribution")
    displayed = decision["choice"]
    if displayed not in probabilities or probabilities[displayed] < max(probabilities.values()) - 1e-6:
        raise ValueError("System One choice does not match the choice distribution")
    return {original_labels[label]: value for label, value in probabilities.items()}


def ask_majority(port, row, index, *, save_probabilities=False):
    count = len(row["answers"])
    first, second = random.Random(index).sample(range(1, count), 2)
    original = list(range(count))
    orders = [original, original[first:] + original[:first], original[second:] + original[:second]]
    started = time.perf_counter()
    passes = []
    for order in orders:
        result = ask(port, row, order, save_probabilities=save_probabilities)
        result["order"] = "".join(chr(65 + option) for option in order)
        passes.append(result)
    elapsed = time.perf_counter() - started

    votes = Counter(result["answer"] for result in passes if result["status"] == "valid")
    winner, votes_for_winner = next(iter(votes.most_common(1)), (None, 0))
    baseline = passes[0]
    majority = votes_for_winner >= 2
    answer = winner if majority else baseline["answer"]
    return {
        "answer": answer,
        "expected": baseline["expected"],
        "correct": answer == baseline["expected"],
        "seconds": elapsed,
        "status": "valid" if majority else baseline["status"],
        "majority": majority,
        "passes": passes,
    }


def gpu_free_mib():
    answer = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(answer.strip())


def main():
    parser = argparse.ArgumentParser(description="Run the local System One exam benchmark.")
    parser.add_argument("kind")
    parser.add_argument("model")
    parser.add_argument("--sample", type=int, help="Random pilot size, with four long warmup questions.")
    parser.add_argument("--nano-runtime", action="store_true", help="Run the original Nano 3.1 package on CUDA.")
    parser.add_argument("--majority-vote", action="store_true", help="Vote across three distinct option orders.")
    parser.add_argument("--save-probabilities", action="store_true", help="Save every choice probability using original option IDs.")
    parser.add_argument("--options-only", action="store_true", help="Send the option texts with an empty question state.")
    parser.add_argument("--evalengine", action="store_true", help="Use the Eval Engine letter-logit readout.")
    parser.add_argument("--normalize-nfc", action="store_true", help="Normalize question and option text to NFC.")
    parser.add_argument("--gpu-layers", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--expect-gpu-layers", type=int)
    args = parser.parse_args()
    if args.evalengine and (args.nano_runtime or args.majority_vote or not args.save_probabilities):
        parser.error("--evalengine needs --save-probabilities and one GGUF read per question")
    gpu_layers = args.gpu_layers if args.gpu_layers is not None else 99
    batch_size = args.batch_size if args.batch_size is not None else 2048

    dataset = DATASET.read_bytes()
    rows = [json.loads(line) for line in dataset.decode("utf-8").splitlines()]
    if args.options_only:
        rows = [dict(row, question="") for row in rows]
    if args.normalize_nfc:
        rows = [
            dict(row, question=unicodedata.normalize("NFC", row["question"]),
                 answers=[unicodedata.normalize("NFC", option) for option in row["answers"]])
            for row in rows
        ]
    probe = os.environ.get("SCHOOLBENCH_PROBE_INDEX")
    smoke = os.environ.get("SCHOOLBENCH_SMOKE")
    if args.sample is not None:
        if not 1 <= args.sample <= len(rows):
            parser.error("--sample must be between 1 and the dataset size")
        indexes = sorted(random.Random(42).sample(range(len(rows)), args.sample))
        suffix = f"-pilot-{args.sample}-cuda" if args.nano_runtime else f"-pilot-{args.sample}-g{gpu_layers}-b{batch_size}"
    elif probe:
        indexes, suffix = [int(probe)], f"-probe-{probe}"
    elif smoke:
        indexes, suffix = list(range(3)), "-smoke"
    else:
        indexes, suffix = list(range(len(rows))), "-full"

    outdir = ROOT / "results" / (args.kind + suffix)
    outdir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": args.model,
        "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
        "runtime": "llama-b12894 /v1/systemone",
    }
    if args.nano_runtime:
        metadata.update(runtime="d3.1-nano native PyTorch BF16 /v1/systemone", device="cuda:0",
                        option_orders=1, instructions=INSTRUCTIONS)
    elif args.sample is not None or any(
        setting is not None for setting in (args.gpu_layers, args.batch_size, args.expect_gpu_layers)
    ):
        metadata.update(
            gpu_layers=gpu_layers,
            batch_size=batch_size,
            expected_gpu_layers=args.expect_gpu_layers,
            context_size=4096,
            option_orders=1,
            instructions=INSTRUCTIONS,
        )
    if args.majority_vote:
        metadata.update(
            option_orders=3,
            order_policy="original and two distinct cyclic rotations, seeded by dataset row index",
            aggregation="majority of original option IDs, ties use original-order decision",
            instructions=INSTRUCTIONS,
        )
    if args.save_probabilities:
        metadata.update(probabilities="systemone output mapped to original option IDs on each pass")
    if args.options_only:
        metadata.update(question_state="empty; original option texts and order")
    if args.normalize_nfc:
        metadata.update(input_normalization="NFC on question and option text")
    if args.evalengine:
        from evalengine_choice import SYSTEM
        metadata.update(
            runtime="llama-b12894 /v1/chat/completions letter readout", context_size=2048,
            system_prompt=SYSTEM, option_orders=1, thinking=False,
            probabilities="softmax of first continuation logits over only the original option letters",
        )
    metadata_path = outdir / "metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"{args.kind}: resume metadata differs")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    output = outdir / "answers.jsonl"
    done = {}
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            done[item["index"]] = item

    if set(done) != set(indexes):
        run(args, rows, indexes, outdir, output, done, gpu_layers, batch_size)
    if args.sample is not None or args.majority_vote or args.save_probabilities:
        times = [done[index]["seconds"] for index in indexes]
        mean = statistics.mean(times)
        summary = {
            ("sample" if args.sample is not None else "questions"): len(times),
            "correct": sum(done[index]["correct"] for index in indexes),
            "valid": sum(done[index]["status"] == "valid" for index in indexes),
            "mean_seconds": mean,
            "median_seconds": statistics.median(times),
            "estimated_full_hours": mean * len(rows) / 3600,
        }
        if args.majority_vote:
            originals = [done[index]["passes"][0]["correct"] for index in indexes]
            outcomes = [done[index]["correct"] for index in indexes]
            summary.update(
                original_order_correct=sum(originals),
                improved=sum(after and not before for before, after in zip(originals, outcomes)),
                worsened=sum(before and not after for before, after in zip(originals, outcomes)),
                no_majority=sum(not done[index]["majority"] for index in indexes),
            )
        (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary), flush=True)
    print(f"{args.kind}: {len(done)}/{len(indexes)} saved", flush=True)


def run(args, rows, indexes, outdir, output, done, gpu_layers, batch_size):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    log_path = outdir / "server.log"
    log_offset = log_path.stat().st_size if log_path.exists() else 0
    measure_placement = args.nano_runtime or args.sample is not None or args.expect_gpu_layers is not None
    before = gpu_free_mib() if measure_placement else None
    if args.nano_runtime:
        command = [NANO_PYTHON, "-B", "-u", "-c", NANO_BOOTSTRAP, args.model, str(port)]
        profile = "CUDA BF16"
    else:
        command = [
            SERVER, "--model", args.model, "--host", "127.0.0.1", "--port", str(port),
            "--ctx-size", "2048" if args.evalengine else "4096",
            "--batch-size", str(batch_size), "--ubatch-size", str(batch_size),
            "--n-gpu-layers", str(gpu_layers), "--parallel", "1",
        ]
        if measure_placement:
            command.extend(["--verbosity", "4", "--fit", "off"])
        profile = f"{gpu_layers} layers requested"
    ready_status = "ready" if args.nano_runtime else "ok"
    print(f"{args.kind}: {len(done)}/{len(indexes)} saved, loading {profile}", flush=True)
    with log_path.open("ab") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited with code {proc.returncode}. See {log_path}")
                try:
                    if request(port, "/health", timeout=2).get("status") == ready_status:
                        break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"Server startup timed out. See {log_path}")

            def read_question(row):
                return ask(port, row, save_probabilities=args.save_probabilities)

            if args.evalengine:
                from evalengine_choice import setup
                read_question = setup(request, port, rows[indexes[0]], INSTRUCTIONS)
            read_question(rows[indexes[0]])
            long_times = []
            if before is not None:
                longest = sorted(
                    range(len(rows)),
                    key=lambda i: len(rows[i]["question"]) + sum(map(len, rows[i]["answers"])),
                )[-4:]
                long_times = [read_question(rows[index])["seconds"] for index in longest]
                with log_path.open("rb") as reader:
                    reader.seek(log_offset)
                    startup = reader.read()
                if args.nano_runtime:
                    matches = re.findall(rb"NANO_PLACEMENT ([^\r\n]+)", startup)
                    if not matches:
                        raise RuntimeError(f"Nano device verification missing from {log_path}")
                    placement = json.loads(matches[-1])
                else:
                    matches = re.findall(rb"offloaded (\d+)/(\d+) layers to GPU", startup)
                    if not matches:
                        raise RuntimeError(f"GPU placement missing from {log_path}")
                    actual_layers, total_layers = map(int, matches[-1])
                    if args.expect_gpu_layers is not None and actual_layers != args.expect_gpu_layers:
                        raise RuntimeError(f"Expected {args.expect_gpu_layers} GPU layers, got {actual_layers}/{total_layers}")
                    placement = {"actual_gpu_layers": [actual_layers, total_layers]}
                memory = {
                    **placement,
                    "free_before_mib": before,
                    "free_after_warmup_mib": gpu_free_mib(),
                    "long_question_seconds": long_times,
                }
                (outdir / "placement.json").write_text(json.dumps(memory, indent=2), encoding="utf-8")
                print(json.dumps(memory), flush=True)

            with (outdir / "runtime-events.jsonl").open("a", encoding="utf-8") as events:
                events.write(json.dumps({
                    "batch_size": 1 if args.nano_runtime else batch_size,
                    "ubatch_size": None if args.nano_runtime else batch_size,
                    "saved_answers": len(done), "probe": os.environ.get("SCHOOLBENCH_PROBE_INDEX"),
                }) + "\n")
            with output.open("a", encoding="utf-8") as answers:
                for index in indexes:
                    if index in done:
                        continue
                    if args.majority_vote:
                        result = ask_majority(port, rows[index], index, save_probabilities=args.save_probabilities)
                    else:
                        result = read_question(rows[index])
                    item = {"index": index, **result}
                    answers.write(json.dumps(item) + "\n")
                    answers.flush()
                    done[index] = item
                    count = len(done)
                    if (count <= 100 and count % 10 == 0) or count % 100 == 0 or count == len(indexes):
                        print(f"{args.kind}: {count}/{len(indexes)} saved", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
