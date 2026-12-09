"""Measure single-card d3-flash throughput at several server slot counts."""
import argparse
import hashlib
import json
import random
import re
import socket
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from decision_gguf_full import DATASET, SERVER, ask, gpu_free_mib, request


SLOT_COUNTS = (1, 2, 4)
EXPECTED_LAYERS = (33, 33)


def measure(model, rows, indexes, slots, baseline, log_path):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [
        SERVER, "--model", model, "--host", "127.0.0.1", "--port", str(port),
        "--n-gpu-layers", "99", "--parallel", str(slots), "--ctx-size", "4096",
        "--batch-size", "1024", "--ubatch-size", "1024", "--fit", "off", "--verbosity", "4",
    ]
    free_before = gpu_free_mib()
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"server exited with code {process.returncode}")
                try:
                    if request(port, "/health", timeout=2).get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("server did not become ready")

            startup = log_path.read_bytes()
            match = re.findall(rb"offloaded (\d+)/(\d+) layers to GPU", startup)
            if not match or tuple(map(int, match[-1])) != EXPECTED_LAYERS:
                raise RuntimeError(f"expected {EXPECTED_LAYERS} GPU layers, found {match[-1:]}")

            def send(index):
                return {"index": index, **ask(port, rows[index])}

            longest = sorted(
                range(len(rows)),
                key=lambda i: len(rows[i]["question"]) + sum(map(len, rows[i]["answers"])),
            )[-8:]
            with ThreadPoolExecutor(max_workers=slots) as pool:
                list(pool.map(send, longest))
                free_after = gpu_free_mib()
                started = time.perf_counter()
                answers = list(pool.map(send, indexes))
                elapsed = time.perf_counter() - started
            if any(row["status"] != "valid" for row in answers):
                raise ValueError("Invalid answer during throughput measurement")
            times = [row["seconds"] for row in answers]
            return {
                "status": "ok",
                "actual_gpu_layers": EXPECTED_LAYERS,
                "free_before_mib": free_before,
                "free_after_warmup_mib": free_after,
                "questions": len(answers),
                "wall_seconds": elapsed,
                "questions_per_second": len(answers) / elapsed,
                "median_request_seconds": statistics.median(times),
                "p95_request_seconds": statistics.quantiles(times, n=20, method="inclusive")[-1],
                "correct": sum(row["correct"] for row in answers),
                "same_answers_as_full_single_slot": sum(
                    row["answer"] == baseline[row["index"]]["answer"] for row in answers
                ),
            }, answers
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("baseline", type=Path, help="Complete one-pass d3-flash run")
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample", type=int, default=768)
    args = parser.parse_args()
    dataset = DATASET.read_bytes()
    rows = [json.loads(line) for line in dataset.decode("utf-8").splitlines()]
    if not 8 <= args.sample <= len(rows):
        parser.error("--sample must be between 8 and the dataset size")
    indexes = sorted(random.Random(42).sample(range(len(rows)), args.sample))
    baseline_meta = json.loads((args.baseline / "metadata.json").read_text(encoding="utf-8"))
    dataset_hash = hashlib.sha256(dataset).hexdigest()
    if baseline_meta["dataset_sha256"] != dataset_hash or Path(baseline_meta["model"]) != args.model:
        raise ValueError("Throughput benchmark does not match the baseline model and dataset")
    baseline = {
        row["index"]: row for line in (args.baseline / "answers.jsonl").read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))
    }
    if set(baseline) != set(range(len(rows))):
        raise ValueError("Throughput baseline must be complete")

    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": str(args.model), "dataset_sha256": dataset_hash, "sample_indexes": indexes,
        "context_total": 4096, "batch_size": 1024, "gpu_layers": EXPECTED_LAYERS,
    }
    summary_file = args.output / "summary.json"
    if summary_file.exists():
        saved = json.loads(summary_file.read_text(encoding="utf-8"))
        if saved["metadata"] != json.loads(json.dumps(metadata)):
            raise ValueError("Throughput resume metadata differs")
        print(json.dumps(saved), flush=True)
        return

    profiles = {}
    for slots in SLOT_COUNTS:
        print(f"Throughput: {slots} concurrent requests, {len(indexes)} questions", flush=True)
        log_path = args.output / f"slots-{slots}.log"
        try:
            result, answers = measure(args.model, rows, indexes, slots, baseline, log_path)
        except (OSError, RuntimeError, ValueError) as error:
            if slots == 1:
                raise
            result = {"status": "failed", "error": str(error)}
        else:
            with (args.output / f"slots-{slots}-answers.jsonl").open("w", encoding="utf-8") as file:
                file.writelines(json.dumps(answer) + "\n" for answer in answers)
        profiles[str(slots)] = result
        print(json.dumps(result), flush=True)
    result = {"metadata": metadata, "profiles": profiles}
    temporary = summary_file.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(summary_file)


if __name__ == "__main__":
    main()
