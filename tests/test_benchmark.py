"""The benchmark: honest rows, refusals kept as results, and a comparison that names what got better or worse."""

import copy

from mwi_lab.experiments.benchmark import QUICK, compare, image_algorithms, run_benchmark, run_one, summary


def test_quick_benchmark_counts_every_target_and_repeats_exactly():
    result = run_benchmark(QUICK["algorithms"], QUICK["cases"], QUICK["seeds"])
    assert len(result["rows"]) == 3 * 3 * 2
    targets = {"clean": 1, "two_targets": 2, "empty": 0}
    for row in result["rows"]:
        assert row["failed"] is None
        assert row["found"] + row["missed"] == len(row["errors_mm"]) == targets[row["case"]]
        assert row["seed"] >= 1000  # smaller seeds are for tuning
    again = run_one(("bpa", "two_targets", 1000))
    first = next(r for r in result["rows"] if (r["algorithm"], r["case"], r["seed"]) == ("bpa", "two_targets", 1000))
    assert {k: v for k, v in again.items() if k != "time_s"} == {k: v for k, v in first.items() if k != "time_s"}
    assert len(summary(result)) == 1 + 3


def test_clean_target_is_found_by_the_basic_algorithms():
    for algorithm in ("das", "bpa"):
        row = run_one((algorithm, "clean", 1000))
        assert row["found"] == 1 and row["errors_mm"][0] < 5.0, row


def test_an_algorithm_that_cannot_run_is_a_miss_with_its_reason():
    row = run_one(("rma", "clean", 1000))  # needs a flat array
    assert row["found"] == 0 and row["missed"] == 1 and row["failed"]
    assert "rma" in image_algorithms()


def test_compare_names_better_and_worse():
    old = run_benchmark(["das"], ["clean"], [1000])
    assert compare(old, old) == ["No difference in 1 pictures."]
    worse = copy.deepcopy(old)
    worse["rows"][0].update(found=0, missed=1, false_spots=old["rows"][0]["false_spots"] + 2)
    lines = compare(old, worse)
    assert len(lines) == 2 and all(line.startswith("worse") for line in lines)
    assert all(line.startswith("better") for line in compare(worse, old))
