"""Experimental two-way llama.cpp Q5 pilot; compares existing BF16 answers."""
import argparse, ctypes as c, hashlib, json, math, os, random, re, statistics, subprocess, sys, time
from collections import Counter
from pathlib import Path
os.add_dll_directory(r'H:\VizIdeas-tools\llama-b12894-omni')
lib=c.CDLL(r'H:\VizIdeas-tools\llama-b12894-omni\llama.dll')
P=c.c_void_p; I=c.c_int32; U=c.c_uint32; F=c.c_float; B=c.c_bool; Z=c.c_size_t
class MP(c.Structure):
 _fields_=[('devices',P),('overrides',P),('gpu',I),('split',I),('load',I),('lazy',I),('main',I),('tensor_split',P),('progress',P),('userdata',P),('kv',P),('vocab',B),('check',B),('extra',B),('nohost',B),('noalloc',B),('mtp',B)]
class CP(c.Structure):
 _fields_=[('n_ctx',U),('n_batch',U),('n_ubatch',U),('n_seq',U),('n_rs',U),('n_out',U),('n_out_seq',U),('threads',I),('threads_batch',I),('ctx_type',I),('rope_type',I),('pool',I),('attention',I),('flash',I),('rope_base',F),('rope_scale',F),('yarn_ext',F),('yarn_attn',F),('yarn_fast',F),('yarn_slow',F),('yarn_ctx',U),('cb',P),('cbdata',P),('type_k',I),('type_v',I),('moe_size',Z),('moe_share',F),('abort',P),('abortdata',P),('embeddings',B),('offload',B),('no_perf',B),('op_offload',B),('swa',B),('kv_unified',B),('samplers',P),('n_samplers',Z),('other',P)]
class Batch(c.Structure):
 _fields_=[('n',I),('token',P),('embd',P),('pos',P),('nseq',P),('seq',P),('logits',P)]
def fn(name,args,ret):
 f=getattr(lib,name);f.argtypes=args;f.restype=ret;return f
root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Run Basal Q5 through the patched native llama.cpp backend.")
parser.add_argument("profile", choices=["mini", "max", "nano", "omni-mini"])
parser.add_argument("model", type=Path)
parser.add_argument("--gpu-layers", type=int)
parser.add_argument("--vote-with", type=Path, help="Reuse a matching full original-order Basal Max run.")
parser.add_argument("--vote-tokens", type=Path, help="Prepared prompt tokens for the two rotated orders.")
parser.add_argument("--causal", action="store_true")
parser.add_argument("--output", type=Path)
parser.add_argument("--audit-sample", action="store_true", help="Run 12 seed-42 questions plus the six longest prompts.")
parser.add_argument("--min-free-vram", type=int, default=0, help="Require this many free MiB before model load.")
args = parser.parse_args()
kind = args.profile
controlled = args.output is not None
if bool(args.vote_with) != bool(args.vote_tokens):
    parser.error("--vote-with and --vote-tokens must be used together")
if args.vote_with and (not controlled or kind != "max" or args.causal):
    parser.error("Voting requires a separate --output and bidirectional max profile")
if not controlled and (args.gpu_layers is not None or args.causal or args.audit_sample or args.min_free_vram):
    parser.error("Use --output for a new configuration to keep historical results separate.")

token_file = root / f"results/q5-{kind}-full-tokens.json"
corpus = json.loads(token_file.read_text(encoding="utf-8"))
longest = sorted(corpus, key=lambda row: len(row["ids"]), reverse=True)[:6]
smoke = bool(os.environ.get("SCHOOLBENCH_SMOKE")) and not controlled
ref = corpus[:3] if smoke else corpus
if args.audit_sample:
    excluded = {item["index"] for item in longest} | {0}
    candidates = [item for item in corpus if item["index"] not in excluded]
    ref = random.Random(42).sample(candidates, 12) + longest

outdir = args.output or root / "results" / f"q5-two-way-{kind}-{'smoke' if smoke else 'full'}"
outdir.mkdir(parents=True, exist_ok=True)
requested = args.gpu_layers if args.gpu_layers is not None else -1 if kind in ("nano", "mini") else 28
meta = {
    "profile": kind,
    "model_path": str(args.model),
    "runtime": "llama-b12894 patched Gemma dense-only bidirectional",
    "gpu_layers": requested,
    "dataset_sha256": hashlib.sha256((root / "data/llmzszl-test.jsonl").read_bytes()).hexdigest(),
    "tokens_sha256": hashlib.sha256(token_file.read_bytes()).hexdigest(),
    "library_sha256": hashlib.sha256(Path(r"H:/VizIdeas-tools/llama-b12894-omni/llama.dll").read_bytes()).hexdigest(),
    "reading": "one-way" if args.causal else "two-way, sliding layers causal",
    "orders": 1,
    "calibration": False,
}
if controlled:
    with args.model.open("rb") as model_file:
        model_hash = hashlib.file_digest(model_file, "sha256").hexdigest()
    meta.update(
        model_sha256=model_hash, context=4096, batch_size=1024, micro_batch_size=1024,
        cpu_threads=8, warmup_count=7, target_count=len(ref),
        sample_indexes=[item["index"] for item in ref] if args.audit_sample else None,
        timing="native llama_decode wall time; per-question prompt cache cleared",
    )
from benchmark import read_results

original = {}
rotations = {}
if args.vote_with:
    if outdir.resolve() == args.vote_with.resolve():
        raise ValueError("Voting needs a separate output directory")
    previous = json.loads((args.vote_with / "metadata.json").read_text(encoding="utf-8"))
    match_fields = ("profile", "model_sha256", "runtime", "library_sha256", "gpu_layers",
                    "dataset_sha256", "tokens_sha256", "reading", "orders", "calibration",
                    "context", "batch_size", "micro_batch_size", "cpu_threads", "timing")
    if any(previous.get(key) != meta[key] for key in match_fields):
        raise ValueError("Basal vote configuration differs from the original run")
    original_answers = args.vote_with / "answers.jsonl"
    original = read_results(original_answers)
    vote_bytes = args.vote_tokens.read_bytes()
    prepared = json.loads(vote_bytes)
    if (prepared["dataset_sha256"] != meta["dataset_sha256"] or prepared["base_tokens_sha256"] != meta["tokens_sha256"]):
        raise ValueError("Rotated prompts use a different dataset")
    rotations = {row["index"]: row["passes"] for row in prepared["rows"]}
    if (len(rotations) != len(prepared["rows"]) or set(rotations) != set(original)
            or set(original) != {item["index"] for item in corpus}):
        raise ValueError("Voting inputs do not cover the same complete split")
    meta.update(
        orders=3,
        aggregation="majority of original option IDs, ties use original-order decision",
        original_answers_sha256=hashlib.sha256(original_answers.read_bytes()).hexdigest(),
        vote_tokens_sha256=hashlib.sha256(vote_bytes).hexdigest(),
        new_orders=2,
    )

m = outdir / "metadata.json"
if m.exists() and json.loads(m.read_text(encoding="utf-8")) != meta:
    raise ValueError(f"Resume metadata differs: {m}")
m.write_text(json.dumps(meta, indent=2), encoding="utf-8")

output = outdir / "answers.jsonl"
done = read_results(output)
target_indexes = {item["index"] for item in ref}
if not set(done).issubset(target_indexes):
    raise ValueError("Saved answers differ from requested indexes")
if len(done) == len(ref):
    print(kind, "already complete", flush=True)
    sys.exit(0)

def gpu_memory():
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    used, free = map(int, raw.strip().split(","))
    return {"used_mib": used, "free_mib": free}

def save_hardware(event, **details):
    row = {"event": event, "timestamp": time.time(), **details}
    with (outdir / "gpu-telemetry.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(row) + "\n")

if controlled:
    initial_memory = gpu_memory()
    save_hardware("before_load", **initial_memory)
    if initial_memory["free_mib"] < args.min_free_vram:
        raise RuntimeError(f"Need {args.min_free_vram} MiB free before loading; found {initial_memory['free_mib']} MiB.")

offload = None
if controlled:
    @c.CFUNCTYPE(None, I, c.c_char_p, P)
    def forward_log(level, data, _):
        global offload
        text = data.decode("utf-8", errors="replace")
        match = re.search(r"offloaded (\d+)/(\d+) layers to GPU", text)
        if match:
            offload = (int(match[1]), int(match[2]))
        sys.stderr.write(text)

    fn("llama_log_set", [type(forward_log), P], None)(forward_log, None)

ggml = c.CDLL(r"H:\VizIdeas-tools\llama-b12894-omni\ggml.dll")
ggml.ggml_backend_load_all_from_path.argtypes = [c.c_char_p]
ggml.ggml_backend_load_all_from_path(os.fsencode(r"H:\VizIdeas-tools\llama-b12894-omni"))
fn("llama_backend_init", [], None)()
mp = fn("llama_model_default_params", [], MP)()
mp.gpu = requested
cp = fn("llama_context_default_params", [], CP)()
cp.n_ctx, cp.n_batch, cp.n_ubatch = 4096, 1024, 1024
cp.threads = cp.threads_batch = 8
model = fn("llama_model_load_from_file", [c.c_char_p, MP], P)(os.fsencode(args.model), mp)
if not model:
    raise RuntimeError("model loading failed")
ctx = fn("llama_init_from_model", [P, CP], P)(model, cp)
if not ctx:
    raise RuntimeError("context loading failed")
fn("llama_set_causal_attn", [P, B], None)(ctx, args.causal)
if fn("llama_get_causal_attn", [P], B)(ctx) != args.causal:
    raise RuntimeError("Unexpected attention mode")
mem = fn("llama_get_memory", [P], P)(ctx)
clear = fn("llama_memory_clear", [P, B], None)
batch = fn("llama_batch_get_one", [c.POINTER(I), I], Batch)
decode = fn("llama_decode", [P, Batch], I)
logits = fn("llama_get_logits_ith", [P, I], c.POINTER(F))

def decode_choice(item):
    ids, codes = item["ids"], item["codes"]
    if not 0 < len(ids) <= 1024:
        raise ValueError("Prompt does not fit physical batch")
    arr = (I * len(ids))(*ids)
    clear(mem, True)
    work = batch(arr, len(ids))
    start = time.perf_counter()
    rc = decode(ctx, work)
    elapsed = time.perf_counter() - start
    if rc:
        raise RuntimeError(f"decode failed: {rc}")
    raw = logits(ctx, -1)
    if not raw:
        raise RuntimeError("Missing logits")
    values = [raw[k] for k in codes]
    if not all(math.isfinite(v) for v in values):
        raise RuntimeError("Nonfinite logits")
    best = max(range(len(values)), key=values.__getitem__)
    return best, values, elapsed


def evaluate(item):
    best, _, elapsed = decode_choice(item)
    answer = chr(65 + best)
    return {"index": item["index"], "answer": answer, "expected": item["expected"],
            "correct": answer == item["expected"], "seconds": elapsed,
            "prompt_tokens": len(item["ids"]), "status": "valid"}


def evaluate_vote(item):
    index = item["index"]
    expected = item["expected"]
    labels = "".join(chr(65 + i) for i in range(len(item["codes"])))
    baseline = original[index]
    if baseline["expected"] != expected or baseline["answer"] not in labels or baseline["status"] != "valid":
        raise ValueError(f"Original-order result is invalid for question {index}")
    passes = [dict(baseline, order=labels, reused=True)]
    for rotation in rotations[index]:
        order = rotation["order"]
        best, logits, elapsed = decode_choice(rotation)
        peak = max(logits)
        weights = [math.exp(value - peak) for value in logits]
        denominator = sum(weights)
        passes.append({
            "order": order, "answer": order[best], "expected": expected,
            "correct": order[best] == expected, "seconds": elapsed, "status": "valid",
            "probabilities": {label: weight / denominator for label, weight in zip(order, weights, strict=True)},
            "prompt_tokens": len(rotation["ids"]),
        })
    votes = Counter(row["answer"] for row in passes)
    winner, count = votes.most_common(1)[0]
    answer = winner if count >= 2 else baseline["answer"]
    new_seconds = sum(row["seconds"] for row in passes[1:])
    return {
        "index": index, "answer": answer, "expected": expected, "correct": answer == expected,
        "seconds": baseline["seconds"] + new_seconds, "new_seconds": new_seconds,
        "status": "valid", "majority": count >= 2, "passes": passes,
    }


try:
    if controlled:
        if offload is None or offload[0] != (offload[1] if requested == -1 else requested):
            raise RuntimeError(f"Expected {requested} GPU layers; runtime reported {offload}")
        print(f"Actual GPU layers: {offload[0]}/{offload[1]}", flush=True)
        for warmup in [corpus[0], *longest]:
            row = evaluate(warmup)
            if args.vote_with and row["answer"] != original[row["index"]]["answer"]:
                raise ValueError(f"Original-order answer changed for question {row['index']}")
            if args.vote_with:
                evaluate_vote(warmup)
        save_hardware("after_warmup", gpu_layers=offload[0], total_layers=offload[1], **gpu_memory())
    print(kind, "saved", len(done), "/", len(ref), flush=True)
    with output.open("a", encoding="utf-8", buffering=1) as file:
        for item in ref:
            if item["index"] in done:
                continue
            row = evaluate_vote(item) if args.vote_with else evaluate(item)
            file.write(json.dumps(row) + "\n")
            done[row["index"]] = row
            n = len(done)
            if (n <= 100 and n % 10 == 0) or n % 100 == 0 or n == len(ref):
                timing_key = "new_seconds" if args.vote_with else "seconds"
                mean = statistics.mean(v[timing_key] for v in done.values())
                print(f"{kind} {n}/{len(ref)} {mean:.3f}s/q, ETA {(len(ref)-n)*mean/3600:.1f}h", flush=True)
                if controlled:
                    save_hardware("progress", completed=n, **gpu_memory())
    summary = {"n": len(done), "correct": sum(v["correct"] for v in done.values()),
               "seconds": sum(v["seconds"] for v in done.values())}
    if args.vote_with:
        summary.update(
            original_order_correct=sum(v["passes"][0]["correct"] for v in done.values()),
            improved=sum(v["correct"] and not v["passes"][0]["correct"] for v in done.values()),
            worsened=sum(not v["correct"] and v["passes"][0]["correct"] for v in done.values()),
            no_majority=sum(not v["majority"] for v in done.values()),
            new_seconds=sum(v["new_seconds"] for v in done.values()),
        )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)
finally:
    fn("llama_free", [P], None)(ctx)
    fn("llama_model_free", [P], None)(model)
    fn("llama_backend_free", [], None)()
