"""Infer parameters for the notebook's four models using one pooled count vector per condition and exposure."""

import argparse
from contextlib import contextmanager
import fcntl
from importlib.metadata import version
import io
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
import time

from prepare_counts import HERE, counts_at, json_file, sha

MODELS = ("homo", "Z2P", "Dis2P", "hetero3")
TIMES = (25., 50., 100.)
DEFAULTS = {**json.loads((HERE / "sampler_settings.json").read_text()), "lambda_prior_bounds": [-5., 2.]}
EXTRA = {"homo": {}, "Z2P": {"p_prior_bounds": [1., 1.]}, "Dis2P": {"std_prior_factor": 3.},
         "hetero3": {"p_prior_bounds": [1., 1.], "std_prior_factor": 3.}}


def time_label(t):
    return str(int(t)) if float(t).is_integer() else repr(float(t))


def exposure_times(values):
    times = sorted(map(float, values))
    if not times or any(not math.isfinite(t) or t <= 0 for t in times) or len(set(times)) != len(times):
        raise ValueError("Use distinct, positive, finite cutoffs in minutes.")
    return times


def runtime():
    return dict(packages={k: version(k) for k in ("pymc", "pytensor", "arviz", "numpy", "pandas", "scipy", "xarray", "h5netcdf")},
                code={k: sha((HERE/k).read_bytes()) for k in ("inference.py", "infer_models.py", "prepare_counts.py")})


@contextmanager
def lock(path):
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is working on {path.parent}") from None
        yield


def initialize(inputs, output, times=TIMES, draws=None, chains=None, cores=None, seed=None):
    times = exposure_times(times)
    sampling = DEFAULTS.copy()
    sampling.update({k:v for k,v in dict(draws=draws, chains=chains, cores=cores).items() if v is not None})
    if set(sampling) != {"draws","chains","cores","threshold","correlation_threshold","lambda_prior_bounds"}:
        raise ValueError("Check the five keys in sampler_settings.json.")
    if (any(type(sampling[k]) is not int for k in ("draws", "chains", "cores")) or
            sampling["draws"] < 2 or not 1 <= sampling["cores"] <= sampling["chains"] or (seed is not None and seed < 0)):
        raise ValueError("Require draws >= 2, 1 <= cores <= chains, and a nonnegative optional seed.")
    if not all(type(sampling[k]) in (int, float) and 0 < sampling[k] < 1 for k in ("threshold","correlation_threshold")):
        raise ValueError("Use sampler thresholds strictly between 0 and 1.")
    raw = (inputs/"catalog.json").read_bytes()
    catalog = json.loads(raw)
    if catalog["schema"] != 1 or not catalog["points"] or any(times[-1] > p["duration"] for p in catalog["points"]):
        raise ValueError("Requested cutoffs exceed the prepared exposure or catalog is invalid.")
    settings = dict(schema=1, inputs=str(inputs.resolve()), catalog_sha256=sha(raw), grid=catalog["grid"],
                    points=catalog["points"], times=times, sampling=sampling,
                    model_kwargs=EXTRA, requested_seed=seed, runtime=runtime())
    output.mkdir(parents=True, exist_ok=True)
    with lock(output/".plan.lock"):
        file = output / "plan.json"
        if file.exists():
            plan = json.loads(file.read_text())
            if {k:v for k,v in plan.items() if k != "base_seed"} != settings:
                raise ValueError(f"Inputs, cutoffs, software or sampling settings changed. Choose a new analysis folder: {output}")
            return plan
        if any(p.name != ".plan.lock" for p in output.iterdir()):
            raise ValueError(f"Refusing to mix with existing files in {output}")
        plan = dict(**settings, base_seed=secrets.randbits(63) if seed is None else int(seed))
        json_file(file.with_suffix(".tmp"), plan)
        file.with_suffix(".tmp").replace(file)
        return plan


def infer_folder(out, point, t):
    return out / f"p{point:04d}" / ("t" + time_label(t))

def completion_record(path):
    """New results use infer.json; earlier signed runs keep their original marker."""
    current = path / "infer.json"
    return current if current.is_file() else path / "fit.json"


def load_infer(path, signature, point, t, model):
    info = json.loads(completion_record(path).read_text())
    if (info["plan_sha256"], info["point"], info["time"], info["model"]) != (signature, point, t, model):
        raise ValueError(f"Mismatched inference: {path}")
    if not math.isfinite(info["logml"]) or not all((path/n).is_file() for n in ("posterior.nc", "summary.csv")):
        raise ValueError(f"Incomplete inference: {path}")
    return info


def rename_records(output):
    """Rename metadata in a completed analysis; never rewrite its signed plan or posterior."""
    raw = (output/"plan.json").read_bytes()
    plan, signature = json.loads(raw), sha(raw)
    expected = len(plan["points"])*len(plan["times"])
    with lock(output/".submit.lock"):
        marker = output/"maps"/"finished.json"
        done = json.loads(marker.read_text())
        if (done["partial"] or done["times"] != plan["times"] or done["comparisons"] != expected
                or done.get("inferences", done.get("fits")) != expected*len(MODELS)):
            raise ValueError("Only a completed analysis with final maps can be renamed.")
        changes = []
        for p in plan["points"]:
            pid = p["point"]
            root = output/f"p{pid:04d}"
            if (root/".fit.lock").exists():
                changes.append((root/".fit.lock", root/".infer.lock"))
            for t in plan["times"]:
                for model in MODELS:
                    path = infer_folder(output, pid, t)/model
                    load_infer(path, signature, pid, t, model)
                    if (path/"fit.json").exists():
                        changes.append((path/"fit.json", path/"infer.json"))
        for _, new in changes:
            if new.exists():
                raise FileExistsError(f"Both old and new names exist; nothing renamed: {new}")
        for old, new in changes:
            old.rename(new)
        if "fits" in done:
            done["inferences"] = done.pop("fits")
            with tempfile.TemporaryDirectory(dir=marker.parent) as tmp:
                staged = Path(tmp)/marker.name
                json_file(staged, done)
                staged.replace(marker)
        print(f"Verified {expected*len(MODELS):,} inferences; renamed {len(changes):,} metadata files.")


def run_points(output, ids):
    import arviz as az
    import numpy as np
    import pandas as pd
    import inference as cih
    raw = (output/"plan.json").read_bytes()
    plan, signature = json.loads(raw), sha(raw)
    if plan["runtime"] != runtime():
        raise ValueError("Worker code or package versions do not match the analysis plan.")
    settings = plan["sampling"]
    cap = os.getenv("INFERENCE_CPUS")
    if ((cap and settings["cores"] > int(cap)) or
        (os.getenv("PBS_JOBID") and hasattr(os, "sched_getaffinity") and settings["cores"] > len(os.sched_getaffinity(0)))):
        raise ValueError("SMC cores exceed this job's CPU request or affinity.")
    points = {p["point"]:p for p in plan["points"]}
    for pid in ids:
        p = points[pid]
        point_dir = output/f"p{pid:04d}"
        point_dir.mkdir(exist_ok=True)
        with lock(point_dir/".infer.lock"):
            payload = (Path(plan["inputs"])/p["file"]).read_bytes()
            if sha(payload) != p["sha256"]:
                raise ValueError(f"Prepared kill history changed: {p['file']}")
            with np.load(io.BytesIO(payload), allow_pickle=False) as z:
                data = dict(z)
            for t in plan["times"]:
                folder = infer_folder(output, pid, t)
                folder.mkdir(exist_ok=True)
                counts = counts_at(data, t)
                table = pd.DataFrame({k:data[k] for k in ("simulation","seed","killer_id")}).assign(kills=counts, exposure=t)
                tmp = folder/"counts.tmp"
                table.to_csv(tmp, index=False, compression="gzip")
                tmp.replace(folder/"counts.csv.gz")
                for model in MODELS:
                    dest = folder/model
                    if dest.exists():
                        load_infer(dest, signature, pid, t, model)
                        continue
                    key = json.dumps([plan["base_seed"], pid, t, model]).encode()
                    seed = int(sha(key)[:16], 16)
                    print(f"Inferring point {pid} | {t:g} min | {model} | {len(counts)} killers", flush=True)
                    start = time.monotonic()
                    fn = getattr(cih, f"inference_{model}")
                    with tempfile.TemporaryDirectory(dir=folder, prefix=f".{model}-") as tmp:
                        stage = Path(tmp)/model
                        stage.mkdir()
                        idata = fn(counts, t, **settings, **plan["model_kwargs"][model], random_seed=seed,
                                   pointwise_loglik=False)["idata"]
                        evidence = cih.smc_log_evidence(idata)
                        ss = getattr(idata, "sample_stats", {})
                        vals = np.asarray(ss["log_marginal_likelihood"] if "log_marginal_likelihood" in ss
                                          else idata.attrs["log_marginal_likelihood"], dtype=float).ravel()
                        if len(vals) != settings["chains"] or not np.all(np.isfinite(vals)) or not np.isfinite(evidence):
                            raise ValueError(f"Missing final SMC evidence for one or more chains: {model} at {pid}, {t}")
                        idata.to_netcdf(stage/"posterior.nc")
                        az.summary(idata).to_csv(stage/"summary.csv")
                        json_file(stage/"infer.json", dict(plan_sha256=signature, point=pid, time=t, model=model,
                                  seed=seed, n=len(counts), kills=int(counts.sum()), zero_killers=int((counts==0).sum()),
                                  logml=evidence, chain_logml=vals.tolist(), seconds=time.monotonic()-start))
                        stage.rename(dest)
                    print(f"Saved {dest}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    init = cmds.add_parser("init")
    init.add_argument("--inputs", type=Path, required=True)
    init.add_argument("--output", type=Path, required=True)
    init.add_argument("--times", type=float, nargs="+", default=TIMES)
    for key in ("draws", "chains", "cores"):
        init.add_argument("--"+key, type=int, default=DEFAULTS[key])
    init.add_argument("--seed", type=int)
    infer = cmds.add_parser("infer")
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--points", type=int, nargs="+", required=True)
    upgrade = cmds.add_parser("rename-records", help="Update metadata names after all jobs finish")
    upgrade.add_argument("--output", type=Path, required=True)
    a = vars(p.parse_args())
    command = a.pop("command")
    if command == "init":
        initialize(**a)
    elif command == "rename-records":
        rename_records(a["output"])
    else:
        run_points(a["output"], a["points"])
