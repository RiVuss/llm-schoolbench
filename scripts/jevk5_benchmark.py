"""Run JevK5 through its official GGUF client on LLMzSzL."""
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from benchmark import DATA, ROOT, digest, read_results
from onejev_benchmark import LLAMA, OUT as ONEJEV_PILOT, wait_ready

MODEL_DIR = Path(r"H:\OllamaModels\JevK5")
MODEL = MODEL_DIR / "jevk5-4b-v0.3-Q5_K_M.gguf"
MODEL_REVISION = "ec67b0bfce5119a8b11a2cdb430bb43e3fa3e82a"
MODEL_SHA256 = "b1df9869dd14c0f5b243fa956dd985f0141c3d23ec4847da4c503c73c1050601"
CLIENT_REVISION = "f944fe37ff1d5ed3830aa4c8d88b7189c8c1268a"
PORT = 18093
BASE = f"http://127.0.0.1:{PORT}"
INSTRUCTION = "Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a."


def ask(client, row):
    choices = {chr(65 + i): text for i, text in enumerate(row["answers"])}
    result = client.decide(row["question"], {
        "type": "choice",
        "instructions": INSTRUCTION,
        "criteria": choices,
    })
    if set(result["probabilities"]) != choices.keys() or result["choice"] not in choices:
        raise ValueError(f"Unexpected JevK5 decision: {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run the full dataset instead of the 30-item pilot")
    args = parser.parse_args()
    client_path = MODEL_DIR / CLIENT_REVISION
    required = (MODEL, LLAMA, client_path / "jevk5" / "gguf.py")
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    sys.path.insert(0, str(client_path))
    from jevk5.gguf import JevK5GGUF

    class CheckedJevK5(JevK5GGUF):
        def _post(self, path, payload):
            result = super()._post(path, payload)
            if path == "/completion" and (result.get("truncated") or result.get("tokens_predicted") != 1):
                raise ValueError("JevK5 expected exactly one output token and an untruncated prompt")
            return result

    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    data_hash = digest(DATA)
    if args.full:
        indexes = list(range(len(rows)))
        out = ROOT / "results" / "jevk5-4b-v03-q5-full"
    else:
        reference = json.loads((ONEJEV_PILOT / "metadata.json").read_text(encoding="utf-8"))
        if reference["dataset_sha256"] != data_hash:
            raise ValueError("The dataset differs from the OneJev pilot")
        indexes = reference["sample_indexes"]
        out = ROOT / "results" / "jevk5-4b-v03-q5-pilot-n30-seed42"

    if any(not 2 <= len(rows[i]["answers"]) <= 16 for i in indexes):
        raise ValueError("The requested sample needs more than one decision pass for some questions")

    cmd = [str(LLAMA), "--model", str(MODEL), "--host", "127.0.0.1", "--port", str(PORT),
           "--ctx-size", "8192", "--n-gpu-layers", "99", "--parallel", "1",
           "--batch-size", "512", "--ubatch-size", "512", "--no-context-shift",
           "--log-verbosity", "4"]
    runtime = subprocess.check_output([str(LLAMA), "--version"], stderr=subprocess.STDOUT, text=True).strip()
    meta = {
        "model": "alibiserikbay/JevK5-GGUF 4B v0.3",
        "model_file": str(MODEL), "model_revision": MODEL_REVISION, "model_sha256": MODEL_SHA256,
        "quantization": "Q5_K_M", "dataset_sha256": data_hash, "dataset_count": len(rows),
        "target_count": len(indexes), "sample_indexes": None if args.full else indexes,
        "runtime": runtime, "command": cmd, "client_revision": CLIENT_REVISION,
        "instruction": INSTRUCTION, "temperature": 1.22, "knockout_temperature": 0.93,
        "answer_method": "official JevK5GGUF choice readout, one pass, no reasoning",
        "timing": "sequential client wall time after model load and warmup",
    }
    out.mkdir(parents=True, exist_ok=True)
    metadata_path = out / "metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text(encoding="utf-8")) != meta:
        raise ValueError(f"Existing metadata differs: {metadata_path}")
    metadata_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    answers_path = out / "answers.jsonl"
    done = read_results(answers_path)
    if not set(done).issubset(indexes):
        raise ValueError("Saved indexes do not match the requested sample")
    pending = [i for i in indexes if i not in done]

    if pending:
        log_path = out / "llama-server.log"
        print(f"JevK5: {len(done)}/{len(indexes)} saved; starting llama.cpp", flush=True)
        with log_path.open("a", encoding="utf-8") as log:
            server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                wait_ready(server, BASE, log_path, "JevK5 llama.cpp")
                client = CheckedJevK5(BASE, temperature=1.22, knockout_temperature=0.93, timeout_s=120)
                ask(client, rows[0])
                with answers_path.open("a", encoding="utf-8", buffering=1) as output:
                    for idx in pending:
                        row = rows[idx]
                        before = client.missing
                        started = time.perf_counter()
                        result = ask(client, row)
                        elapsed = time.perf_counter() - started
                        expected = chr(65 + row["correct_answer_index"])
                        item = {
                            "index": idx, "answer": result["choice"], "expected": expected,
                            "correct": result["choice"] == expected, "status": "valid",
                            "seconds": elapsed, "server_seconds": client.last_seconds,
                            "input_tokens": result["input_tokens"], "probabilities": result["probabilities"],
                            "used_missing_letter_floor": client.missing > before,
                        }
                        output.write(json.dumps(item, ensure_ascii=False) + "\n")
                        done[idx] = item
                        n = len(done)
                        if not args.full or (n <= 100 and n % 10 == 0) or n % 100 == 0 or n == len(indexes):
                            print(f"JevK5 {n}/{len(indexes)} index={idx} {elapsed:.3f}s", flush=True)
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()

    items = list(done.values())
    times = [item["seconds"] for item in items]
    mean = statistics.mean(times)
    correct = sum(item["correct"] for item in items)
    summary = {
        "attempted": len(items), "correct": correct, "accuracy": correct / len(items), "invalid": 0,
        "missing_letter_floor_count": sum(item["used_missing_letter_floor"] for item in items),
        "mean_seconds": mean, "median_seconds": statistics.median(times),
        "estimated_full_dataset_hours": mean * len(rows) / 3600,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
