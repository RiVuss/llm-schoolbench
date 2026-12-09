"""Verify and aggregate local benchmark progress on one recorded response-time clock."""

import argparse
from bisect import bisect_right
from decimal import Decimal
import itertools
import json
import math

from snapshot_benchmark import REPORTS, RUNS, SNAPSHOT, dataset_key, load_run


CLOCK = REPORTS / "response-clock.json"


def validated_timelines():
    key = dataset_key()
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    configurations = snapshot["configurations"]
    if len(configurations) != len(RUNS) or {item["id"]: item["run"] for item in configurations} != {run.id: run.run for run in RUNS}:
        raise ValueError("Local entries differ from the benchmark snapshot")

    for item in configurations:
        _, correct, durations = load_run(item["run"], key, timed=True)
        # Preserve precision when a short request is added to many hours of recorded time.
        elapsed = [float(total) for total in itertools.accumulate(Decimal(seconds) for seconds in durations)]
        if item["questions"] != len(key) or item["correct"] != correct[-1] or item["totalSeconds"] != elapsed[-1]:
            raise ValueError(f"{item['run']}: final totals differ from the benchmark snapshot")
        yield item["id"], elapsed, correct


def handoff_times(timelines):
    """Include each strict change of leader on the visible clock."""
    events = sorted(
        (time, index)
        for index, (_, elapsed, correct) in enumerate(timelines)
        for time, (before, after) in zip(elapsed, itertools.pairwise([0, *correct]))
        if after > before
    )
    counts = [0] * len(timelines)
    leader = 0
    for time, arrivals in itertools.groupby(events, key=lambda event: event[0]):
        for _, index in arrivals:
            counts[index] += 1
        highest = max(counts)
        if highest > counts[leader]:
            leader = counts.index(highest)
            if time >= 10:
                yield time


def build_clock():
    timelines = list(validated_timelines())
    vote_runs = {run.id for run in RUNS if "majority vote" in run.configuration}
    single_pass = [timeline for timeline in timelines if timeline[0] not in vote_runs]
    finishes = [elapsed[-1] for _, elapsed, _ in timelines]
    end = math.ceil(max(finishes))
    count = 280
    ratio = end / 5
    geometric = [round(5 * ratio ** (index / (count - 1)), 3) for index in range(count)]
    minutes = [1, 2, 5, 10, 15, 20, 30, 60]
    hours = [2, 4, 8, 16, 24]
    times = sorted({0, 10, 30, *(minute * 60 for minute in minutes),
                    *(hour * 3600 for hour in hours), *geometric, *finishes,
                    *handoff_times(timelines), *handoff_times(single_pass)})

    runs = []
    for identifier, elapsed, correct in timelines:
        answered = [bisect_right(elapsed, seconds) for seconds in times]
        runs.append({
            "id": identifier,
            "correct": [int(correct[index - 1]) if index else 0 for index in answered],
            "answered": answered,
        })
    return {"times": times, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate the committed response-clock snapshot")
    args = parser.parse_args()
    clock = build_clock()
    rendered = json.dumps(clock, allow_nan=False, separators=(",", ":")) + "\n"
    if args.check:
        if CLOCK.read_text(encoding="utf-8") != rendered:
            raise SystemExit("Response-clock snapshot differs from verified records. Run without --check to refresh it.")
    else:
        CLOCK.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"Verified {len(clock['runs'])} local timelines at {len(clock['times'])} common elapsed-time checkpoints.")


if __name__ == "__main__":
    main()
