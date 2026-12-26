"""Inspect, but never execute, the single map exported in the SDFG example."""
import json
import sys

import dace

graph = dace.SDFG.from_json(json.load(sys.stdin))
entry, = (n for n in graph.start_state.nodes() if isinstance(n, dace.nodes.MapEntry))
count = int(entry.map.range.num_elements())
print(f"Imported map: {entry.map.range}; iterations: {count}")
if count != 4:
    sys.exit("Do not execute: expected four iterations for the four-element arrays.")
