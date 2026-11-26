"""Submit the count extraction, optional pilot, parallel inferences and final maps."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from infer_models import MODELS, TIMES, completion_record, exposure_times, infer_folder, initialize, load_infer, lock, runtime, time_label
from prepare_counts import HERE, json_file, sha


def receipts(directory):
    ledger = directory / "submitted.tsv"
    return dict(line.split("\t") for line in ledger.read_text().splitlines()) if ledger.exists() else {}


def submit(directory, tag, args, cpus, memory, wall, retry):
    ledger = directory / "submitted.tsv"
    latest = receipts(directory)
    name = "if" + sha(str(directory.resolve()).encode())[:5] + "_" + tag
    if tag in latest:
        job = latest[tag]
        if job == "PENDING":
            raise ValueError(f"Unconfirmed submission {name}. Check qstat and {ledger} before retrying (see README).")
        if not retry:
            print(f"{name}: already submitted as {job}; use --retry only for a finished, incomplete job.")
            return
        check = subprocess.run(["qstat", "-xf", "-F", "json", job], capture_output=True, text=True)
        if check.returncode:
            raise ValueError(f"Could not verify {job}; no duplicate submitted. {check.stderr.strip()}")
        info = json.loads(check.stdout)["Jobs"].get(job, {})
        if info.get("Job_Name") != name or info.get("job_state") != "F":
            print(f"{name}: {job} is not confirmed finished; skipping.")
            return
    wrapper = Path.home()/"bin/bsub"
    if not wrapper.is_file():
        raise ValueError("Submit from Imperial with ~/bin/bsub installed.")
    # This wrapper builds a shell line and may return zero even when qsub failed.
    command = ["env", f"INFERENCE_CPUS={cpus}", "bash", HERE/"run_job.sh", *args]
    with ledger.open("a", buffering=1) as f:
        print(tag, "PENDING", sep="\t", file=f)
        result = subprocess.run([sys.executable, str(wrapper), "-n", name, "-p", str(cpus), "-m", str(memory),
                                 "-t", wall, *(shlex.quote(str(s)) for s in command)],
                                cwd=HERE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        job = re.search(r"(?m)^(\d+(?:\.[\w.-]+)?)\s*$", result.stdout)
        if result.returncode or not job:
            raise ValueError(f"{result.stdout}\nNo confirmed job ID for {name}; check qstat and {ledger}.")
        print(tag, job[1], sep="\t", file=f)
        print(f"{name}: {job[1]} ({cpus} CPUs, {memory} GB total, {wall})", flush=True)


def completed(output, plan):
    return {(p["point"], t, model) for p in plan["points"] for t in plan["times"] for model in MODELS
            if completion_record(infer_folder(output, p["point"], t)/model).is_file()}


def chunk_width(pilot_secs, wall_secs):
    # Allow for compilation at job start and for conditions slower than the pilot.
    return min(10, max(1, math.floor(max(0, wall_secs-600) / max(1, 2*pilot_secs))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare","pilot","full","status","maps"))
    p.add_argument("--times", type=float, nargs="+", default=TIMES, help="Cumulative observation times in minutes")
    p.add_argument("--work", type=Path, default=Path(os.environ.get("INFERENCE_WORK", HERE/"work")))
    p.add_argument("--name", help="Optional new analysis label; reuses prepared inputs, keeps results separate")
    eph = os.environ.get("EPHEMERAL") or f"/rds/general/user/{os.environ.get('USER','')}/ephemeral"
    p.add_argument("--source", type=Path, default=Path(eph)/"section3_grid10", help="Used only for prepare")
    p.add_argument("--retry", action="store_true", help="Resubmit missing work only after PBS confirms the last job finished")
    p.add_argument("--skip-pilot", action="store_true", help="Start full directly, one job per condition, including the pilot point")
    p.add_argument("--through-batch", type=int, metavar="N", help="Only consider batches 1 through N of the full grid (default: all)")
    p.add_argument("--walltime", help="PBS walltime HH:MM:SS (default: 8h prepare/infer, 1h maps)")
    p.add_argument("--memory", type=int, help="Total GB (default: 16 per inference job, 4 for prepare/maps)")
    a = p.parse_args()
    if a.skip_pilot and a.stage != "full":
        p.error("--skip-pilot applies only to full.")
    if a.through_batch is not None and (a.stage != "full" or a.through_batch < 1):
        p.error("--through-batch requires full and a positive batch number.")
    times = exposure_times(a.times)
    wall = a.walltime or ("01:00:00" if a.stage=="maps" else "08:00:00")
    if not re.fullmatch(r"\d{2,3}:[0-5]\d:[0-5]\d", wall):
        p.error("--walltime must be HH:MM:SS")
    h,m,s = map(int,wall.split(":"))
    wall_secs = h*3600+m*60+s
    memory = a.memory if a.memory is not None else (16 if a.stage in ("pilot","full") else 4)
    if memory < 1 or wall_secs < 1:
        p.error("Memory and walltime must be positive.")
    work = a.work.resolve()
    inputs = work/"inputs"
    output = work/("analysis_" + "_".join(map(time_label, times)))
    if a.name is not None:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", a.name):
            p.error("--name must start with a letter and contain only letters, numbers, hyphens or underscores.")
        output = output.with_name(output.name + "_" + a.name)
    work.mkdir(exist_ok=True, parents=True)
    if a.stage == "prepare":
        with lock(work/".submit.lock"):
            if (inputs/"catalog.json").is_file():
                if json.loads((inputs/"catalog.json").read_text())["source_root"] != str(a.source.resolve()):
                    p.error("This work folder already holds inputs from a different source. Set --work to a new directory.")
                print(f"Inputs ready: {inputs}. Next: bash submit_inference.sh pilot")
                return
            if not a.source.is_dir():
                p.error(f"Cannot read the simulation directory: {a.source}")
            submit(work, "prep", ["prepare","--source",a.source.resolve(),"--output",inputs], 1, memory, wall, a.retry)
        return
    if not (inputs/"catalog.json").is_file():
        print(f"Waiting for prepared inputs at {inputs}. Use 'prepare', then 'status'.")
        if a.stage != "status":
            raise SystemExit(1)
        return
    if a.stage == "pilot" or a.skip_pilot:
        initialize(inputs, output, times)
    if not (output/"plan.json").is_file():
        print(f"Counts ready. Next: bash submit_inference.sh pilot --times {' '.join(map(time_label,times))}"
              + (f" --name {a.name}" if a.name else ""))
        print("Or use full --skip-pilot for one job per condition.")
        if a.stage != "status":
            raise SystemExit(1)
        return
    raw = (output/"plan.json").read_bytes()
    plan = json.loads(raw)
    ids = [p["point"] for p in plan["points"]]
    pilot = 454 if 454 in ids else ids[0]
    keys = [(t,m) for t in times for m in MODELS]
    with lock(output/".submit.lock"):
        layout = output/"batches.json"
        batches = json.loads(layout.read_text()) if layout.is_file() else None
        done = completed(output, plan)
        def ready(i):
            return all((i,t,m) in done for t,m in keys)
        print(f"{len(done):,}/{len(ids)*len(keys):,} inferences | "
              f"{sum(ready(i) for i in ids):,}/{len(ids):,} conditions complete | {output}", flush=True)
        if a.stage=="status":
            if (output/"maps"/"finished.json").is_file():
                print(f"Maps ready: {output/'maps'}")
            elif len(done) == len(ids)*len(keys):
                print("All four-model comparisons are ready. Next stage: maps.")
            elif batches is not None:
                print(f"Full grid: {len(batches)} planned batches. Use qstat -u $USER for live jobs.")
            elif ready(pilot):
                print("Pilot complete. Next stage: full. Use qstat -u $USER for live jobs.")
            else:
                print("Pilot not complete yet. Use qstat -u $USER for live jobs.")
            return
        if a.stage=="maps":
            if (output/"maps"/"finished.json").is_file():
                print(f"Maps ready: {output/'maps'}")
            elif len(done) != len(ids)*len(keys):
                p.error("Inferences are incomplete. Check status before requesting final maps.")
            else:
                submit(output, "maps", ["maps","--output",output], 1, memory, wall, a.retry)
            return
        current_runtime = runtime()
        def infer(tag, chunk):
            if plan["runtime"] != current_runtime:
                p.error("This plan belongs to another code or software version. Use --name to start a new analysis.")
            submit(output, tag, ["infer","--output",output,"--points",*chunk],
                   plan["sampling"]["cores"], memory, wall, a.retry)
        if a.stage=="pilot":
            if batches is not None and any(pilot in batch for batch in batches):
                print("The full grid already includes the pilot condition; no separate job submitted.")
            elif ready(pilot):
                print("Pilot complete. Next stage: full.")
            else:
                infer("pilot", [pilot])
            return
        # Keep membership stable on subsequent submissions, even if walltime changes.
        if batches is None:
            if a.skip_pilot:
                if "pilot" in receipts(output) and not ready(pilot):
                    p.error("A pilot was already submitted for this analysis. Finish or retry it before switching modes.")
                batches = [[i] for i in ids]
                print("No pilot timing used: one batch per condition, including the pilot point.")
            else:
                if not ready(pilot):
                    p.error("Wait for the pilot, or use full --skip-pilot to start directly.")
                inferences = [load_infer(infer_folder(output,pilot,t)/m, sha(raw), pilot,t,m) for t,m in keys]
                pilot_secs = sum(f["seconds"] for f in inferences)
                n = chunk_width(pilot_secs, wall_secs)
                pending = [i for i in ids if i != pilot]
                batches = [pending[j:j+n] for j in range(0,len(pending),n)]
                print(f"Pilot sampling and saving: {pilot_secs/60:.1f} min for {len(keys)} inferences.")
            json_file(layout.with_suffix(".tmp"), batches)
            layout.with_suffix(".tmp").replace(layout)
        elif not ready(pilot) and not any(pilot in batch for batch in batches):
            p.error("This grid was planned with a separate pilot. Complete or retry that pilot first.")
        print(f"Full grid: {len(batches)} planned batches.")
        if a.through_batch is not None:
            batches = batches[:a.through_batch]
            print(f"This submission considers only the first {len(batches)} batch(es).")
        for i, chunk in enumerate(batches, 1):
            remaining = [pid for pid in chunk if not ready(pid)]
            if remaining:
                infer(f"b{i:03d}", remaining)


if __name__=="__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
