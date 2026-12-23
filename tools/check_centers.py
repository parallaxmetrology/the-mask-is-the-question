"""Recalculate the descriptive summaries from saved normalized center coordinates."""

import csv
import math
import statistics
from pathlib import Path

with (Path(__file__).resolve().parents[1] / "docs/centers.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len({r["id"] for r in rows}) == 112
for axis in "xy":
    cols = [c for c in rows[0] if c.endswith("_" + axis) and not c.startswith("combined_")]
    assert len(cols) == 13
    spans = {}
    for r in rows:
        pts = [float(r[c]) for c in cols]
        assert 0 <= min(pts) <= max(pts) <= 1
        spans[r["id"]] = max(pts) - min(pts)
    print(
        axis,
        "median span",
        round(statistics.median(spans.values()), 5),
        "maximum",
        max(spans, key=spans.get),
        round(max(spans.values()), 5),
    )
    if axis == "x":
        assert max(spans, key=spans.get) == "P112"
near = sum(math.hypot(float(r["edges_x"]) - 0.5, float(r["edges_y"]) - 0.5) < 0.05 for r in rows)
assert near == 83
print("Full edge field within 0.05 of the middle", near, "of", len(rows))
