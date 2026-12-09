"""Prepare the exact option orders already scored by d3-flash for Basal Max."""
import hashlib
import json
from pathlib import Path

from basal.prompt import letter_ids, model_format, render
from transformers import AutoTokenizer

from decision_gguf_full import DATASET, INSTRUCTIONS, ROOT


def main():
    flash = ROOT / "results/d3-flash-q4-vote3-full"
    original_tokens = ROOT / "results/q5-max-full-tokens.json"
    cache = ROOT / "results/q5-max-vote-tokens.json"
    config = ROOT / "local/configs/basal-max-config"
    data = DATASET.read_bytes()
    flash_answers = (flash / "answers.jsonl").read_bytes()
    base_tokens = original_tokens.read_bytes()
    fingerprint = {
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "flash_answers_sha256": hashlib.sha256(flash_answers).hexdigest(),
        "base_tokens_sha256": hashlib.sha256(base_tokens).hexdigest(),
        "tokenizer_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(config.glob("*.json"))
        },
    }
    meta = json.loads((flash / "metadata.json").read_text(encoding="utf-8"))
    if meta["dataset_sha256"] != fingerprint["dataset_sha256"] or meta["option_orders"] != 3:
        raise ValueError("Unexpected Flash reference experiment")
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if all(saved.get(key) == value for key, value in fingerprint.items()):
            print(f"Reusing rotations for {len(saved['rows'])} questions.", flush=True)
            return

    tokenizer = AutoTokenizer.from_pretrained(config, local_files_only=True)
    fmt = model_format(config)
    rows = []
    for index, (line, reference_line, baseline) in enumerate(zip(
        data.decode("utf-8").splitlines(), flash_answers.decode("utf-8").splitlines(),
        json.loads(base_tokens), strict=True,
    )):
        row = json.loads(line)
        reference = json.loads(reference_line)
        labels = "".join(chr(65 + i) for i in range(len(row["answers"])))
        expected = labels[row["correct_answer_index"]]
        orders = [item["order"] for item in reference["passes"]]
        if (
            index != reference["index"] or index != baseline["index"]
            or expected != reference["expected"] or expected != baseline["expected"]
            or len(orders) != 3 or orders[0] != labels or len(set(orders)) != 3
            or any(sorted(order) != list(labels) for order in orders)
        ):
            raise ValueError(f"Invalid order reference at question {index}")

        rotations = []
        for order in orders[1:]:
            options = [row["answers"][ord(label) - 65] for label in order]
            prompt = render(tokenizer, row["question"], INSTRUCTIONS, options, fmt=fmt)
            ids = tokenizer(prompt, add_special_tokens=False).input_ids
            codes = letter_ids(tokenizer, prompt, len(options), fmt=fmt)
            if not 0 < len(ids) <= 1024 or len(codes) != len(options):
                raise ValueError(f"Invalid rotated prompt at question {index}")
            rotations.append({"order": order, "ids": ids, "codes": codes})
        rows.append({"index": index, "passes": rotations})

    temporary = cache.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({**fingerprint, "rows": rows}), encoding="utf-8")
    temporary.replace(cache)
    print(f"Prepared {len(rows)} pairs of rotated Basal prompts.", flush=True)


if __name__ == "__main__":
    main()
