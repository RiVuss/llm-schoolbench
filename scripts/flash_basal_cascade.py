import argparse
import hashlib
import json
import math
from pathlib import Path


DATASET = Path(__file__).resolve().parents[1] / "data/llmzszl-test.jsonl"
BUDGETS = (10, 25)


def read_run(directory, dataset_hash):
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("dataset_sha256") != dataset_hash:
        raise ValueError(f"{directory}: dataset hash does not match")

    rows = {}
    with (directory / "answers.jsonl").open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            index = item["index"]
            if index in rows:
                raise ValueError(f"{directory}: duplicate question {index}")
            rows[index] = item
    return rows, metadata


def confidence_margin(probabilities, labels):
    if not isinstance(probabilities, dict) or probabilities.keys() != set(labels):
        raise ValueError("Missing or incomplete first-pass probabilities")
    values = list(probabilities.values())
    if not all(
        type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1
        for value in values
    ) or not math.isclose(sum(values), 1, abs_tol=1e-4):
        raise ValueError("Invalid first-pass probabilities")
    high, next_high = sorted(values, reverse=True)[:2]
    return high - next_high


def metrics(rows):
    count = len(rows)
    correct = sum(row["answer"] == row["expected"] for row in rows)
    seconds = sum(row["seconds"] for row in rows)
    return {
        "correct": correct,
        "accuracy": correct / count,
        "sum_seconds": seconds,
        "mean_seconds": seconds / count,
    }


def replay(flash, basal, dataset, outdir):
    pairs = []
    for index in sorted(flash):
        item = flash[index]
        first = item["passes"][0]
        fallback = basal[index]
        labels = "".join(chr(65 + n) for n in range(len(dataset[index]["answers"])))
        expected = labels[dataset[index]["correct_answer_index"]]
        if first["order"] != labels:
            raise ValueError(f"Question {index}: original option order missing")
        if expected != first["expected"] or expected != item["expected"] or expected != fallback["expected"]:
            raise ValueError(f"Question {index}: answer keys differ")
        margin = confidence_margin(first.get("probabilities"), labels)
        pairs.append((index, first, fallback, margin))

    # Routing uses only the first Flash pass. Dataset index breaks ties independently of the answer key.
    ranked = sorted(pairs, key=lambda pair: (pair[3], pair[0]))
    selected_by_budget = {
        str(percent): {pair[0] for pair in ranked[:len(ranked) * percent // 100]}
        for percent in BUDGETS
    }

    comparisons = {
        "flash_first_pass": metrics([first for _, first, _, _ in pairs]),
        "flash_three_passes": metrics([flash[index] for index, _, _, _ in pairs]),
        "basal_only": metrics([fallback for _, _, fallback, _ in pairs]),
    }
    for percent, selected in selected_by_budget.items():
        routed = []
        improved = worsened = 0
        for index, first, fallback, _ in pairs:
            use_basal = index in selected
            answer = fallback["answer"] if use_basal else first["answer"]
            expected = first["expected"]
            seconds = first["seconds"] + (fallback["seconds"] if use_basal else 0)
            routed.append({"answer": answer, "expected": expected, "seconds": seconds})
            improved += first["answer"] != expected and answer == expected
            worsened += first["answer"] == expected and answer != expected
        comparisons[f"flash_then_basal_{percent}pct"] = {
            **metrics(routed),
            "routed_questions": len(selected),
            "improved": improved,
            "worsened": worsened,
        }

    with (outdir / "decisions.jsonl").open("w", encoding="utf-8") as output:
        for index, first, fallback, margin in pairs:
            row = {
                "index": index,
                "expected": first["expected"],
                "flash_answer": first["answer"],
                "flash_three_pass_answer": flash[index]["answer"],
                "basal_answer": fallback["answer"],
                "flash_margin": margin,
                "routes_to_basal": {
                    percent: index in selected for percent, selected in selected_by_budget.items()
                },
            }
            output.write(json.dumps(row) + "\n")
    return comparisons


def main():
    parser = argparse.ArgumentParser(description="Replay Flash-to-Basal routing on saved benchmark answers.")
    parser.add_argument("--flash", type=Path, required=True, help="Flash three-pass run with per-choice probabilities.")
    parser.add_argument("--basal", type=Path, required=True, help="Complete Basal 3.0 Max run.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="Allow a subset of Flash predictions for a pilot report.")
    args = parser.parse_args()
    dataset_bytes = DATASET.read_bytes()
    dataset_hash = hashlib.sha256(dataset_bytes).hexdigest()
    dataset = [json.loads(line) for line in dataset_bytes.decode("utf-8").splitlines()]
    indexes = set(range(len(dataset)))
    flash, flash_meta = read_run(args.flash, dataset_hash)
    basal, _ = read_run(args.basal, dataset_hash)
    if flash_meta.get("option_orders") != 3 or not flash_meta.get("probabilities"):
        raise ValueError("Flash must use three orders and save the original-ID probabilities")
    if set(basal) != indexes:
        raise ValueError("Basal must contain the complete test split")
    if not flash or not set(flash) <= indexes or (not args.pilot and set(flash) != indexes):
        raise ValueError("Flash must contain the complete test split for a full replay")

    if args.output.resolve() in (args.flash.resolve(), args.basal.resolve()):
        raise ValueError("Write the replay to a separate directory")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "questions": len(flash),
        "pilot": args.pilot,
        "dataset_sha256": dataset_hash,
        "flash_source": str(args.flash),
        "basal_source": str(args.basal),
        "routing_rule": "lowest first-pass top-two probability margin, ties by dataset index",
        "timing": "replay of Flash HTTP latency plus selected Basal native decode times; excludes model switches",
        "variants": replay(flash, basal, dataset, args.output),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
