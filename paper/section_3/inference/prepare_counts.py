"""Extract only the pooled killer identities and their credited kill times."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import tempfile
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
AXES = ("alpha", "sigma_mu", "sigma_r")
GRID = json.loads((HERE / "section2_grid.json").read_text())
POINTS = list(product(*(GRID[key] for key in AXES)))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_file(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode())))


def extract_condition(read, row, dest):
    """Follow the saved roster (including a partially pooled last replicate)."""
    import numpy as np

    pooled = Path(row["kills_data_path"])
    if pooled.is_absolute() or len(pooled.parts) != 2 or ".." in pooled.parts or pooled.name != "kills_data.csv":
        raise ValueError(f"Invalid pooled table path: {pooled}")
    cells = csv_rows(read(str(pooled)))
    runs = csv_rows(read(str(pooled.parent / "runs_summary.csv")))
    duration = float(row["exposure"])
    if not math.isfinite(duration) or duration <= 0 or not cells or len(cells) != int(row["n_observations"]):
        raise ValueError(f"Invalid exposure or roster: {pooled}")
    roster = {(int(c["simulation"]), int(c["killer_id"])): i for i, c in enumerate(cells)}
    if len(roster) != len(cells) or any(float(c["exposure"]) != duration for c in cells):
        raise ValueError(f"Duplicate cells or unequal exposures: {pooled}")
    run_ids = [int(r["simulation"]) for r in runs]
    if (len(runs) != int(row["n_simulations"]) or len(set(run_ids)) != len(runs)
            or set(run_ids) != {sid for sid, _ in roster}):
        raise ValueError(f"Replicate IDs disagree: {pooled}")
    times, owners, targets = [], [], []
    for r, sid in zip(runs, run_ids):
        n, seed = int(r["n_killers"]), int(r["seed"])
        if (float(r["duration"]) != duration or any(
                not (0 <= kid < n) or int(cells[i]["seed"]) != seed for (s, kid), i in roster.items() if s == sid)):
            raise ValueError(f"Replicate identities or exposure disagree: {pooled}, {sid}")
        if r["run_path"] != f"runs/run_{sid:04d}":
            raise ValueError(f"Unexpected replicate path: {r['run_path']}")
        events = read(str(pooled.parent / r["run_path"] / "events.csv.gz"))
        seen = set()
        with gzip.open(io.BytesIO(events), "rt", newline="") as f:
            reader = csv.DictReader(f)
            if not {"event", "time", "killer_id", "target_id"} <= set(reader.fieldnames or []):
                raise ValueError("Missing event columns")
            for event in reader:
                if event["event"] != "target_killed":
                    continue
                t, target = float(event["time"]), int(event["target_id"])
                if not 0 <= t <= duration or not 0 <= target < int(r["n_targets"]) or target in seen:
                    raise ValueError(f"Invalid or repeated target kill: {pooled}, {sid}, {event}")
                seen.add(target)
                if not event["killer_id"]:  # Same unattributed-event policy as kills_per_cell().
                    continue
                kid = int(event["killer_id"])
                if not 0 <= kid < n:
                    raise ValueError(f"Invalid primary killer: {kid}")
                i = roster.get((sid, kid))
                if i is not None:
                    times.append(t); owners.append(i); targets.append(target)
        if len(seen) != int(r["targets_killed"]):
            raise ValueError(f"Missing target kills: {pooled}, replicate {sid}")
    owner = np.asarray(owners, dtype=np.int64)
    endpoint = np.bincount(owner, minlength=len(cells))
    if endpoint.tolist() != [int(c["kills"]) for c in cells] or endpoint.sum() != int(row["total_kills"]):
        raise ValueError(f"Event history disagrees with saved final kill counts: {pooled}")
    np.savez_compressed(dest, time=np.asarray(times, dtype=float), owner=owner,
                        target_id=np.asarray(targets, dtype=int), duration=duration, final_kills=endpoint,
                        **{k: np.array([int(c[k]) for c in cells], dtype=np.int64)
                           for k in ("simulation", "seed", "killer_id")})


def counts_at(data, cutoff):
    import numpy as np

    if not 0 < cutoff <= float(data["duration"]):
        raise ValueError(f"Exposure {cutoff} outside (0, {float(data['duration'])}]")
    return np.bincount(data["owner"][data["time"] <= cutoff], minlength=len(data["killer_id"]))


def prepare(source, output):
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Prepared directory exists: {output}; reuse it or choose a new one.")
    single = (source / "manifest.json").is_file()
    datasets = []
    if single:
        datasets.append((None, source))
    else:
        for i in range(1, 101):
            matches = list((source / f"{i:03d}").glob("run_*/data/manifest.json"))
            if len(matches) != 1:
                raise ValueError(f"Slice {i:03d}: expected one manifest; found {len(matches)}")
            datasets.append((i, matches[0].parent))
    output.parent.mkdir(parents=True, exist_ok=True)
    records, sources, assay = {}, {}, None
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        for idx, data in datasets:
            hashes = dict(line.split("  ", 1)[::-1] for line in (data / "SHA256SUMS").read_text().splitlines())
            def read(rel):
                raw = (data / rel).read_bytes()
                if sha(raw) != hashes[rel]:
                    raise ValueError(f"Checksum mismatch: {data / rel}")
                return raw
            m = json.loads(read("manifest.json"))
            rows = csv_rows(read("summary.csv"))
            if m["status"] != "complete" or m["schema_version"] != 3 or len(rows) != m["completed_conditions"]:
                raise ValueError(f"Not a complete Section 3 grid dataset: {data}")
            settings = {k:m[k] for k in ("base_config", "base_seed", "seed_scheme", "initial_layout")}
            if assay is not None and assay != settings:
                raise ValueError(f"Simulation assay or seed scheme differs across slices: {data}")
            assay = settings
            if idx and (m["cells_per_condition"] != 1000 or m["runs_per_condition"] != 20
                        or m["completed_runs"] != 200 or len(rows) != 10):
                raise ValueError(f"Unexpected Section 3 production slice: {data}")
            for row in rows:
                triple = tuple(float(row[k]) for k in AXES)
                pid = POINTS.index(triple) + 1
                if (pid in records or (idx and (pid - 1)//10 + 1 != idx)
                        or int(row["n_observations"]) != m["cells_per_condition"]
                        or int(row["n_simulations"]) != m["runs_per_condition"]
                        or float(row["exposure"]) != m["base_config"]["duration"]):
                    raise ValueError(f"Duplicate, misplaced or inconsistent condition: {triple}")
                dest = stage / f"p{pid:04d}.npz"
                extract_condition(read, row, dest)
                records[pid] = dict(point=pid, **dict(zip(AXES, triple)), n=int(row["n_observations"]),
                                    duration=float(row["exposure"]), file=dest.name, sha256=sha(dest.read_bytes()),
                                    source=str(data), condition_id=row["condition_id"])
            sources[str(data)] = hashes["manifest.json"]
            print(f"Prepared {len(records)} conditions", flush=True)
        if not records or (not single and len(records) != len(POINTS)):
            raise ValueError("Incomplete input grid.")
        json_file(stage / "catalog.json", dict(schema=1, grid=GRID, source_root=str(source), assay=assay, sources=sources,
                  points=[records[k] for k in sorted(records)]))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="section3_grid10 batch, or one complete run/data for validation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
