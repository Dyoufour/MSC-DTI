"""Recompute unweighted means and sample deviations from the archived fold scores."""

import csv
from math import isfinite
from pathlib import Path
from statistics import mean, stdev


def summarize(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if sorted(int(row["fold"]) for row in rows) != list(range(10)):
        raise ValueError("Expected each fold from 0 through 9 exactly once")
    for metric in ("auroc", "aupr"):
        values = [float(row[metric]) for row in rows]
        if not all(isfinite(value) and 0 <= value <= 1 for value in values):
            raise ValueError(f"Invalid {metric} score")
        yield metric, mean(values), stdev(values)


if __name__ == "__main__":
    path = Path(__file__).with_name("historical_yamanishi_protein_coldstart.csv")
    print("Yamanishi-08 | protein cold start | 10 historical folds")
    print("Metric     Mean     Sample SD")
    for metric, average, deviation in summarize(path):
        print(f"{metric.upper():<10} {average:.5f}  {deviation:.5f}")
