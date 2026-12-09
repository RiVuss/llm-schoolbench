"""Verify the shared Basal Max token sequences against Basal 2.0's local tokenizer."""
import json
from pathlib import Path

from basal.prompt import letter_ids, model_format, render
from transformers import AutoTokenizer

from benchmark import DATA, ROOT, digest

INSTRUCTION = "Wybierz jedn\u0105 poprawn\u0105 odpowied\u017a."


def main():
    config = ROOT / "local/configs/basal-max-config"
    token_file = ROOT / "results/q5-max-full-tokens.json"
    proof_path = ROOT / "results/basal-max-shared-token-proof.json"
    proof = {
        "dataset_sha256": digest(DATA),
        "tokenizer_config_sha256": {p.name: digest(p) for p in sorted(config.glob("*.json"))},
        "shared_tokens_sha256": digest(token_file),
        "question_count": 18821,
    }
    if not proof["tokenizer_config_sha256"]:
        raise FileNotFoundError(config)
    if proof_path.exists() and json.loads(proof_path.read_text(encoding="utf-8")) == proof:
        print("Shared prompts already verified for both Max models.", flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(config, local_files_only=True)
    fmt = model_format(config)
    shared = json.loads(token_file.read_text(encoding="utf-8"))
    if len(shared) != proof["question_count"]:
        raise ValueError(f"Expected {proof['question_count']} shared prompts")
    with DATA.open(encoding="utf-8") as data:
        for index, (line, cached) in enumerate(zip(data, shared, strict=True)):
            row = json.loads(line)
            prompt = render(tokenizer, row["question"], INSTRUCTION, row["answers"], fmt=fmt)
            ids = tokenizer(prompt, add_special_tokens=False).input_ids
            codes = letter_ids(tokenizer, prompt, len(row["answers"]), fmt=fmt)
            expected = chr(65 + row["correct_answer_index"])
            if (index, ids, codes, expected) != (cached["index"], cached["ids"], cached["codes"], cached["expected"]):
                raise ValueError(f"Token layout or decision specification differs at question {index}")
    proof_path.write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(f"Verified tokens and choice IDs for {len(shared)} questions.", flush=True)


if __name__ == "__main__":
    main()
