import argparse
import hashlib
import socket
import json
import random
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "llmzszl-test.jsonl"
OUT = ROOT / "results" / "onejev-4b-q4-pilot-n30-seed42"
MODEL = Path(r"H:\OllamaModels\OneJev-4B\OneJev-4B.Q4_K_M.gguf")
LLAMA = Path(r"H:\VizIdeas-tools\llama-b12894\llama-server.exe")
QEV = Path(r"H:\OllamaModels\OneJev-4B\runtime\Scripts\qev.exe")
LLAMA_PORT = 18086
QEV_PORT = 18087
SEED = 42
COUNT = 30


def api(base, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8")), response.headers


def choice_request(row):
    return {
        "state": row["question"],
        "questions": {
            "exam": {
                "type": "choice",
                "instructions": "Wybierz jedną poprawną odpowiedź.",
                "criteria": {chr(65 + i): text for i, text in enumerate(row["answers"])},
            }
        },
    }


def wait_ready(proc, url, log_path, label):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{label} exited with code {proc.returncode}; see {log_path}")
        try:
            data, _ = api(url, "/health", timeout=3)
            if data.get("status") == "ok":
                print(f"{label} ready: {data}", flush=True)
                return
        except (OSError, urllib.error.URLError, TimeoutError, ValueError):
            time.sleep(1)
    raise TimeoutError(f"{label} did not become ready; see {log_path}")


def main():
    parser = argparse.ArgumentParser(description="Run OneJev on LLMzSzL")
    parser.add_argument("--full", action="store_true", help="Run the full dataset instead of the 30-item pilot")
    args = parser.parse_args()
    out = ROOT / "results" / "onejev-4b-q4-full" if args.full else OUT
    if not MODEL.is_file():
        raise FileNotFoundError(MODEL)
    if not LLAMA.is_file():
        raise FileNotFoundError(LLAMA)
    if not QEV.is_file():
        raise FileNotFoundError(QEV)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    indexes = list(range(len(rows))) if args.full else sorted(random.Random(SEED).sample(range(len(rows)), COUNT))
    dataset_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()
    with MODEL.open("rb") as model_file:
        model_hash = hashlib.file_digest(model_file, "sha256").hexdigest()
    runtime = subprocess.run([str(LLAMA), "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True).stdout.strip()
    meta = {
        "model": "OmniJev/OneJev-4B original GGUF community conversion",
        "model_file": str(MODEL),
        "quantization": "Q4_K_M",
        "model_sha256": model_hash,
        "dataset": str(DATA),
        "dataset_sha256": dataset_hash,
        "dataset_count": len(rows),
        "sample_seed": SEED,
        "sample_count": COUNT,
        "sample_indexes": indexes,
        "runtime": runtime,
        "qev_version": "0.1.4",
        "qev_source_commit": "627efce79d61e7a62f46d21bd1783c1c49e65410",
        "llama_gpu_layers": 99,
        "llama_context": 8192,
        "llama_batch_size": 512,
        "llama_port": LLAMA_PORT,
        "qev_port": QEV_PORT,
        "prompt": "Wybierz jedną poprawną odpowiedź.",
        "prompt_encoding": "UTF-8",
        "answer_method": "OneJev qev System One API; calibrated option probabilities; no text generation",
    }
    if args.full:
        for key in ("sample_seed", "sample_count", "sample_indexes"):
            del meta[key]
        meta["target_count"] = len(indexes)
    metadata_path = out / "metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text(encoding="utf-8")) != meta:
        raise ValueError(f"pilot metadata differs from existing run: {metadata_path}")
    metadata_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    answers_path = out / "answers.jsonl"
    done = {}
    if answers_path.exists():
        for line in answers_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                done[item["index"]] = item
    if not set(done).issubset(indexes):
        raise ValueError("Saved indexes do not match the requested sample")
    if len(done) == len(indexes):
        print(f"Already complete: {len(done)}/{len(indexes)}", flush=True)
        return
    print(f"OneJev: {len(done)}/{len(indexes)} saved", flush=True)
    for port in (LLAMA_PORT, QEV_PORT):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))

    env = dict(__import__("os").environ)
    env["HF_HOME"] = r"H:\HuggingFace"
    env["HF_HUB_CACHE"] = r"H:\HuggingFace\hub"
    llama_log_path = out / "llama-server.log"
    qev_log_path = out / "qev-server.log"
    llama_log = llama_log_path.open("a", encoding="utf-8")
    qev_log = qev_log_path.open("a", encoding="utf-8")
    llama = qev = None
    try:
        llama_cmd = [
            str(LLAMA), "--model", str(MODEL), "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
            "--ctx-size", "8192", "--n-gpu-layers", "99", "--batch-size", "512",
            "--ubatch-size", "512", "--parallel", "1",
        ]
        print("Starting OneJev llama.cpp backend...", flush=True)
        llama = subprocess.Popen(llama_cmd, stdout=llama_log, stderr=subprocess.STDOUT, env=env)
        llama_url = f"http://127.0.0.1:{LLAMA_PORT}"
        wait_ready(llama, llama_url, llama_log_path, "llama.cpp")

        qev_cmd = [
            str(QEV), "serve", "--gguf", str(MODEL), "--tokenizer", "OmniJev/OneJev-4B",
            "--llama-url", llama_url, "--max-branch-tokens", "8192", "--host", "127.0.0.1",
            "--port", str(QEV_PORT),
        ]
        print("Starting OneJev qev decision API...", flush=True)
        qev = subprocess.Popen(qev_cmd, stdout=qev_log, stderr=subprocess.STDOUT, env=env)
        base = f"http://127.0.0.1:{QEV_PORT}"
        wait_ready(qev, base, qev_log_path, "qev")

        # Warm the runtime outside the timed sample.
        warmup, _ = api(base, "/v1/systemone", choice_request(rows[indexes[0]]))
        if warmup.get("answers", {}).get("exam", {}).get("choice") not in choice_request(rows[indexes[0]])["questions"]["exam"]["criteria"]:
            raise ValueError(f"Unexpected OneJev warmup decision: {warmup}")
        for index in indexes:
            if index in done:
                continue
            row = rows[index]
            started = time.perf_counter()
            reply, headers = api(base, "/v1/systemone", choice_request(row))
            elapsed = time.perf_counter() - started
            result = reply.get("answers", {}).get("exam", {})
            answer = result.get("choice")
            expected = chr(65 + row["correct_answer_index"])
            item = {
                "index": index,
                "answer": answer,
                "expected": expected,
                "correct": answer == expected,
                "valid": answer in {chr(65 + i) for i in range(len(row["answers"]))},
                "seconds": elapsed,
                "server_ms": headers.get("x-qev-server-time-ms"),
                "probabilities": result.get("probabilities"),
                "qev": reply.get("qev"),
            }
            done[index] = item
            with answers_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()
            n = len(done)
            if not args.full or (n <= 100 and n % 10 == 0) or n % 100 == 0 or n == len(indexes):
                print(f"OneJev {n}/{len(indexes)} index={index} {elapsed:.3f}s", flush=True)

        ordered = [done[i] for i in indexes]
        times = [x["seconds"] for x in ordered]
        summary = {
            "attempted": len(ordered),
            "correct": sum(bool(x["correct"]) for x in ordered),
            "accuracy": sum(bool(x["correct"]) for x in ordered) / len(ordered),
            "invalid": sum(not x["valid"] for x in ordered),
            "mean_seconds": statistics.mean(times),
            "median_seconds": statistics.median(times),
            "estimated_full_dataset_hours": statistics.mean(times) * len(rows) / 3600,
            "estimate_note": "Sequential requests; client-side elapsed time excludes model load and warmup.",
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        for proc in (qev, llama):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        llama_log.close()
        qev_log.close()


if __name__ == "__main__":
    main()