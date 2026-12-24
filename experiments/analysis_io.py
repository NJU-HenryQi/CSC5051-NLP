import csv
import json
from pathlib import Path
import statistics as st


def read(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def number(value):
    try:
        return float(value)
    except ValueError:
        return value


def load(name, path=Path("runs/analysis")):
    with (path / f"{name}.csv").open() as f:
        return [{k: number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def group(rows, *keys):
    result = {}
    for r in rows:
        key = tuple(r[k] for k in keys)
        result.setdefault(key, []).append(r)
    return result


def bounds(rows, key):
    v = [r[key] for r in rows]
    return {key: st.mean(v), key+"_min": min(v), key+"_max": max(v)}
