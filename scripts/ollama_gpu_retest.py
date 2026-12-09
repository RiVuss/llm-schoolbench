"""Replay selected historical Ollama benchmarks while checking actual GPU offload."""
import argparse
import contextlib
import json
import os
import random
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from benchmark import DATA, ROOT, digest, read_results
from four_model_benchmark import PROMPT, SPECS, req

OLLAMA = "http://127.0.0.1:11436"
BASAL = "http://127.0.0.1:18094"
RUNS = {
    "bielik-11b": (SPECS["bielik-11b"]["model"], "four-model-full-bielik-11b"),
    "gemma-12b": ("gemma4:12b", "gemma-12b-fast"),
    "omni-max": (SPECS["omni-max"]["model"], "four-model-full-omni-max"),
}
STORE = ROOT / "results" / "ollama-gpu-retest"
OFFLOAD = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
DECISION = "Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a."


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextlib.contextmanager
def serve(command, log, url, env):
    port = urlsplit(url).port
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"Local port {port} is already in use") from exc
    with log.open("ab") as output:
        proc = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited {proc.returncode}; see {log}")
                try:
                    req(url, timeout=1)
                    break
                except (OSError, ValueError):
                    time.sleep(0.5)
            else:
                raise TimeoutError(f"Server startup timed out; see {log}")
            yield
        finally:
            stop(proc)


def gpu():
    line = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    used, free = map(int, line.strip().split(","))
    return {"used_mib": used, "free_mib": free}


def ask(variant, model, row, layers):
    choices = {chr(65 + i): value for i, value in enumerate(row["answers"])}
    if variant == "omni-max":
        result = req(BASAL + "/v1/systemone", {
            "state": row["question"], "questions": {"exam": {
                "type": "choice", "instructions": DECISION, "criteria": choices, "option_keys": "hide",
            }},
        })
        choice = result["answers"]["exam"]["choice"]
        return choice if choice in choices else None, None
    opts = {"temperature": 0, "num_predict": 64, "num_ctx": 4096}
    if layers is not None:
        opts["num_gpu"] = layers
    body = {
        "model": model, "stream": False, "options": opts,
        "prompt": PROMPT + "\n\n" + row["question"] + "\n" + "\n".join(f"{k}. {v}" for k, v in choices.items()),
        "format": {
            "type": "object", "properties": {"answer": {"type": "string", "enum": list(choices)}},
            "required": ["answer"], "additionalProperties": False,
        },
    }
    if variant == "gemma-12b":
        body["think"] = False
    result = req(OLLAMA + "/api/generate", body)
    try:
        choice = json.loads(result.get("response", "")).get("answer")
    except (ValueError, AttributeError):
        choice = None
    return choice if choice in choices else None, result.get("eval_count")


@contextlib.contextmanager
def decision_server(variant, model, layers, folder):
    if variant != "omni-max":
        yield
        return
    # Keep Basal's original rendering, calibration and answer protocol.
    bootstrap = """
import os
import basal.server as server

class ExplicitGPU(server.OllamaBackend):
    def body(self, prompt):
        body = super().body(prompt)
        layers = os.environ.get("SCHOOLBENCH_OLLAMA_GPU")
        if layers is not None:
            body["options"]["num_gpu"] = int(layers)
        return body

server.OllamaBackend = ExplicitGPU
server.main()
"""
    env = os.environ.copy()
    if layers is not None:
        env["SCHOOLBENCH_OLLAMA_GPU"] = str(layers)
    else:
        env.pop("SCHOOLBENCH_OLLAMA_GPU", None)
    command = [sys.executable, "-B", "-c", bootstrap, "--model", str(ROOT / SPECS[variant]["config"]),
               "--mode", "ollama", "--ollama-url", OLLAMA, "--ollama-model", model, "--port", "18094"]
    with serve(command, folder / "basal.log", BASAL + "/health", env):
        yield


def snapshot(model):
    models = req(OLLAMA + "/api/ps")["models"]
    return next(row for row in models if row["name"] == model)


def log_after(path, offset):
    with path.open("rb") as stream:
        stream.seek(offset)
        return stream.read().decode("utf-8", errors="replace")


def benchmark(variant, layers, rows, indexes, alias, session_log, model_digest, full=False, expected=None):
    model, historical = RUNS[variant]
    out = STORE / variant / alias
    out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "variant": variant, "model": model, "digest": model_digest, "dataset_sha256": digest(DATA),
        "requested_gpu_layers": layers, "context": 4096, "target_count": len(indexes),
        "sample_indexes": None if full else indexes, "ollama_version": req(OLLAMA + "/api/version")["version"],
        "historical_run": historical, "decision_mode": "existing Basal Ollama" if variant == "omni-max" else "original JSON schema generation",
    }
    if variant == "omni-max":
        metadata["basal_config_sha256"] = {
            p.name: digest(p) for p in sorted((ROOT / SPECS[variant]["config"]).iterdir()) if p.is_file()
        }
    meta_path = out / "metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"Existing run has different metadata: {meta_path}")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    answers = out / "answers.jsonl"
    done = read_results(answers)
    if not set(done).issubset(indexes):
        raise ValueError(f"Unexpected answer indexes: {out}")
    if len(done) == len(indexes):
        return json.loads((out / "summary.json").read_text(encoding="utf-8"))
    before = gpu()
    if full and before["free_mib"] < expected["minimum_start_free_mib"]:
        raise RuntimeError(f'{variant} needs {expected["minimum_start_free_mib"]} MiB free; got {before["free_mib"]} MiB')
    start_log = session_log.stat().st_size
    print(f"{variant} {alias}: {len(done)}/{len(indexes)}, {before['free_mib']} MiB free", flush=True)
    try:
        with decision_server(variant, model, layers, out):
            warmup, _ = ask(variant, model, rows[0], layers)
            if warmup is None:
                raise RuntimeError("Warmup did not return a valid choice")
            # Stress the larger inputs before timing, with the original context.
            for index in STRESS:
                ask(variant, model, rows[index], layers)
            resident = snapshot(model)
            ollama_log = log_after(session_log, start_log)
            (out / "load.log").write_text(ollama_log, encoding="utf-8")
            main_log, _, draft_log = ollama_log.partition("common_speculative_init_result: loading draft model")
            matches = OFFLOAD.findall(main_log)
            actual = tuple(map(int, matches[-1])) if matches else None
            draft_matches = OFFLOAD.findall(draft_log)
            draft = tuple(map(int, draft_matches[-1])) if draft_matches else None
            if actual is None or (layers is not None and actual[0] != min(layers, actual[1])):
                raise RuntimeError(f"{variant} offload mismatch: requested {layers}; logged {actual}")
            if full and list(actual) != expected["actual_gpu_layers"]:
                raise RuntimeError(f"{variant} actual layer split changed: {actual}")
            hardware = {"before_load": before, "after_warmup": gpu(), "ollama": resident, "actual_gpu_layers": actual, "draft_gpu_layers": draft}
            (out / "hardware.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")
            print(f"{variant}: actual {actual[0]}/{actual[1]} GPU layers, {hardware['after_warmup']['free_mib']} MiB free", flush=True)
            with answers.open("a", encoding="utf-8", buffering=1) as file:
                for index in indexes:
                    if index in done:
                        continue
                    row = rows[index]
                    start = time.perf_counter()
                    choice, output_tokens = ask(variant, model, row, layers)
                    elapsed = time.perf_counter() - start
                    key = chr(65 + row["correct_answer_index"])
                    item = {"index": index, "answer": choice, "expected": key, "correct": choice == key,
                            "status": "valid" if choice is not None else "invalid", "seconds": elapsed,
                            "generated_tokens": output_tokens}
                    file.write(json.dumps(item) + "\n")
                    done[index] = item
                    n = len(done)
                    if n % (100 if full else 6) == 0:
                        print(f"{variant} {n}/{len(indexes)}", flush=True)
    finally:
        try:
            req(OLLAMA + "/api/generate", {"model": model, "keep_alive": 0}, timeout=30)
        except (OSError, ValueError):
            pass
    items = [done[idx] for idx in indexes]
    times = [x["seconds"] for x in (items if full else items[:RANDOM_COUNT])]
    report = {
        "n": len(items), "correct": sum(x["correct"] for x in items),
        "invalid": sum(x["status"] != "valid" for x in items),
        "mean_seconds": statistics.mean(times), "median_seconds": statistics.median(times),
        "estimated_full_hours": statistics.mean(times) * len(rows) / 3600,
        "stress_max_seconds": None if full else max(x["seconds"] for x in items[RANDOM_COUNT:]),
        "requested_gpu_layers": layers, "actual_gpu_layers": list(actual),
        "startup_free_mib": before["free_mib"], "after_warmup_free_mib": hardware["after_warmup"]["free_mib"],
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    return report


RANDOM_COUNT = 18
STRESS = []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run the validated configuration from --settings.")
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", help="Explicit audit candidates; all positions must precede this option.")
    parser.add_argument("variants", choices=RUNS, nargs="+")
    args = parser.parse_args()
    if args.full and args.settings is None:
        parser.error("--full requires --settings")
    selected = json.loads(args.settings.read_text(encoding="utf-8")) if args.settings is not None else {}
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    STRESS.extend(sorted(range(1, len(rows)), key=lambda i: len(rows[i]["question"]) + sum(map(len, rows[i]["answers"])), reverse=True)[:4])
    sample = random.Random(42).sample([i for i in range(1, len(rows)) if i not in STRESS], RANDOM_COUNT) + STRESS
    STORE.mkdir(parents=True, exist_ok=True)
    session_log = STORE / f"ollama-{time.time_ns()}.log"
    runtime = shutil.which("ollama")
    if runtime is None:
        raise FileNotFoundError("ollama")
    env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11436", OLLAMA_MODELS=r"H:\OllamaModels",
               OLLAMA_NUM_PARALLEL="1", OLLAMA_MAX_LOADED_MODELS="1")
    with serve([runtime, "serve"], session_log, OLLAMA + "/api/version", env):
        models = {x["name"]: x["digest"] for x in req(OLLAMA + "/api/tags")["models"]}
        for variant in args.variants:
            model, historical = RUNS[variant]
            digest_now = models[model]
            old_metadata = json.loads((ROOT / "results" / historical / "metadata.json").read_text(encoding="utf-8"))
            if old_metadata.get("model_digest", digest_now) != digest_now:
                raise RuntimeError(f"Ollama manifest differs from the original {variant} run")
            if args.full:
                config = selected[variant]
                if digest_now != config["model_digest"]:
                    raise RuntimeError(f"Ollama manifest differs from the audited {variant} run")
                benchmark(variant, config["requested_gpu_layers"], rows, list(range(len(rows))),
                          config["output"], session_log, digest_now, full=True, expected=config)
                continue
            baseline = benchmark(variant, None, rows, sample, "auto", session_log, digest_now)
            assigned, total = baseline["actual_gpu_layers"]
            increments = (1, 2) if variant == "gemma-12b" else (3, 4, 6)
            candidates = args.layers or [assigned + step for step in increments]
            for layers in sorted({min(layers, total) for layers in candidates} - {assigned}):
                try:
                    benchmark(variant, layers, rows, sample, f"gpu-{layers}", session_log, digest_now)
                except (RuntimeError, OSError, ValueError) as exc:
                    print(f"{variant} {layers} layers: {exc}", flush=True)


if __name__ == "__main__":
    main()
