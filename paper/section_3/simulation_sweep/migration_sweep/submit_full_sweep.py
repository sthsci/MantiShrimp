"""Submit the Section 3 production grid from an Imperial login shell."""

import argparse
import hashlib
import json
import os
from itertools import product
from pathlib import Path
import re
import shutil
import subprocess
import sys


CORES = "8"
CPU_ERROR = "Sweep error: --workers 8 exceeds the 1 CPUs reported by NCPUS"
# Older submission ledgers recorded only alpha and sigma_mu, not the full assay.
LEGACY_CONFIG_SHA256 = "5b03d1a418e2212215dcf588433a997f73711e7774881eb9c8eb7965487eaa2d"


def failed_before_start(batch, logs, plan, requested, prefix):
    """Only retry a recorded, finished PBS job with this specific preflight error."""
    pending = {}
    for line in (batch / "submitted.tsv").read_text().splitlines():
        tag, alpha, mu, job = line.split()
        if tag not in plan or (float(alpha), float(mu)) != plan[tag] or not re.fullmatch(r"\d+(?:\.[\w.-]+)?", job):
            raise SystemExit(f"Unrecognised submission record: {line}")
        if requested in ("all", tag) and not (batch / tag).exists():
            pending[tag] = job
    if not pending:
        return {}
    result = subprocess.run(["qstat", "-xf", "-F", "json", *pending.values()], capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"PBS could not verify the original jobs; nothing submitted. {result.stderr.strip()}")
    records = json.loads(result.stdout)["Jobs"]
    eligible = {}
    for tag, job in pending.items():
        status = records.get(job, {})
        err = logs / f"{prefix}_{tag}_err.log"
        if (status.get("Job_Name") == f"{prefix}_{tag}" and status.get("job_state") == "F"
                and str(status.get("Exit_status")) == "1" and err.is_file()
                and CPU_ERROR in err.read_text(errors="replace").splitlines()):
            eligible[tag] = plan[tag]
        else:
            print(f"Skipping {tag} ({job}): original CPU-check failure not confirmed.")
    return eligible


def submit(bundle, batch, wrapper, retry_cpu=None):
    if not shutil.which("qsub") or not wrapper.is_file():
        raise SystemExit("Run this on the Imperial login node with ~/bin/bsub available.")
    subprocess.run(["bash", "run_sweep.sh", "--dry-run", "--workers", CORES], cwd=bundle, check=True)
    config = (bundle / "sweep_config.json").read_bytes()
    grid = json.loads(config)["grid"]
    plan = {f"{i:03d}": pair for i, pair in enumerate(product(grid["alpha"], grid["sigma_mu"]), 1)}
    total = len(plan)
    # The wrapper names logs after jobs; fresh batches must not overwrite old PBS logs.
    batch_id = hashlib.sha256(str(batch.resolve()).encode()).hexdigest()[:6]
    suffix = "" if batch.name == "section3_grid10" else batch_id
    saved = batch / "sweep_config.json"
    if retry_cpu is None:
        try:
            batch.mkdir()
        except FileExistsError:
            raise SystemExit(f"{batch} already exists. No new jobs submitted. Check qstat -u $USER.")
        saved.write_bytes(config)
        with (batch / "slices.tsv").open("x") as out:
            for tag, (alpha, mu) in plan.items():
                print(tag, alpha, mu, sep="\t", file=out)
    else:
        if saved.is_file():
            if json.loads(saved.read_bytes()) != json.loads(config):
                raise SystemExit("Cannot retry: sweep_config.json differs from the original batch.")
        elif hashlib.sha256(config).hexdigest() != LEGACY_CONFIG_SHA256:
            raise SystemExit("Use the unedited original sweep_config.json to retry a legacy batch.")
        if retry_cpu != "all" and retry_cpu not in plan:
            raise SystemExit("Specify a slice such as 001, or all.")
        if retry_cpu == "all" and not any((batch / "001").glob("run_*/data/condition_*/runs/run_*/summary.json")):
            raise SystemExit("Wait for slice 001 to save one complete replicate before retrying the remaining slices.")
        plan = failed_before_start(batch, wrapper.parent.parent / "logs", plan, retry_cpu, "s3g" + suffix)
        if not plan:
            print("No eligible slices: nothing submitted.")
            return
    print(f"Results: {batch}", flush=True)
    ledger, mode, prefix = ("retried.tsv", "a", "s3r") if retry_cpu else ("submitted.tsv", "x", "s3g")
    prefix += suffix
    with (batch / ledger).open(mode, buffering=1) as log:
        for tag, (alpha, mu) in plan.items():
            if retry_cpu:
                # Claim the slice before qsub so a concurrent or interrupted retry cannot duplicate it.
                try:
                    (batch / tag).mkdir()
                except FileExistsError:
                    continue
            result = subprocess.run([
                sys.executable, str(wrapper), "-n", f"{prefix}_{tag}", "-p", CORES, "-m", "8", "-t", "08:00:00",
                "env", f"SWEEP_RUNS_DIR={batch / tag}", f"SWEEP_ALLOCATED_CPUS={CORES}", "bash", str(bundle / "run_sweep.sh"),
                "--alpha", str(alpha), "--sigma-mu", str(mu), "--workers", CORES,
            ], cwd=bundle, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            # The local bsub wrapper does not propagate qsub's exit code.
            job = re.search(r"(?m)^(\d+(?:\.[\w.-]+)?)\s*$", result.stdout)
            if result.returncode or not job:
                raise SystemExit(f"{result.stdout}\nSubmission failed or no PBS job ID for slice {tag}. Check qstat before retrying.")
            print(tag, alpha, mu, job[1], sep="\t", file=log)
            print(f"[{tag}/{total}] submitted {job[1]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, help="New results directory (default: $EPHEMERAL/section3_grid10).")
    parser.add_argument("--retry-cpu", metavar="001|all", help="Retry only confirmed preflight failures in the existing batch.")
    args = parser.parse_args()
    ephemeral = os.environ.get("EPHEMERAL") or f"/rds/general/user/{os.environ['USER']}/ephemeral"
    batch = args.batch or Path(ephemeral) / "section3_grid10"
    submit(Path(__file__).resolve().parent, batch.expanduser().resolve(), Path.home() / "bin/bsub", args.retry_cpu)
