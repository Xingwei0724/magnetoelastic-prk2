"""Load tabulated constant-field results."""
import csv
import numpy as np


def read(path):
    with path.open(encoding="utf8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f, delimiter="\t")]


def key(row):
    return row["ratio"], row["Hy_mT"]


def by_case(path, expected):
    rows = read(path)
    values = {key(r): r for r in rows}
    if set(values) != expected or len(values) != len(rows):
        raise ValueError(f"Unexpected grid in {path}")
    return values


def pair(row, k):
    return np.array([row[x] for x in k])
