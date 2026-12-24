"""One append-only JSONL per process/session, joined by task/run/request/window IDs."""
import json
from threading import Lock
from pathlib import Path
import numpy as np
from realtime import wire


class Journal:
    def __init__(self, path):
        self.path, self.lock = Path(path), Lock()

    def __enter__(self):
        self.file = self.path.open("x")
        return self

    def __call__(self, record):
        line = json.dumps(wire(record),allow_nan=False)
        with self.lock:
            self.file.write(line+"\n")
            self.file.flush()

    def __exit__(self,*args):
        self.file.close()


def metrics(rows):
    groups, windows, timeouts = {},{},0
    fallback = None
    counts = dict(accepted=0, fallback=0, fallback_complete=0, stop_unconfirmed=0)
    for row in rows:
        stage = row["stage"]
        if stage in counts:
            counts[stage] += 1
        if stage == "fallback":
            fallback = row["t_ns"]
        if stage == "fallback_complete" and fallback is not None:
            groups.setdefault("fallback_wait",[]).append(row["t_ns"]-fallback)
            fallback = None
        if stage == "accepted":
            groups.setdefault("accept",[]).append(row["latency_ns"])
            e = row["receipt"]
            windows[e["window_id"]] = e["t_ns"]
        if stage == "observation" and "age_ns" in (row.get("diagnostics") or {}):
            groups.setdefault("image_age",[]).append(row["diagnostics"]["age_ns"])
        if stage == "receipt":
            e = row["receipt"]
            if e["kind"] == "STARTED" and e["window_id"] in windows:
                groups.setdefault("switch_wait",[]).append(e["t_ns"]-windows[e["window_id"]])
        if "elapsed_ns" in row:
            groups.setdefault(stage,[]).append(row["elapsed_ns"])
        if stage=="commit_uncertain" or (stage=="stop_requested" and any(
                word in row["reason"].lower() for word in ("timeout","deadline","expired"))):
            timeouts += 1
    return dict(counts=counts,timeouts=timeouts,ms={k:dict(n=len(v),**dict(zip(("p50","p95","p99"),
                    (np.percentile(v,[50,95,99])/1e6).tolist()))) for k,v in groups.items()})


if __name__ == "__main__":
    import sys
    for path in sys.argv[1:]:
        with open(path) as f:
            print(path,metrics(map(json.loads,f)))
