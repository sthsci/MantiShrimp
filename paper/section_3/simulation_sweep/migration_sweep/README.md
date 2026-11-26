# Section 3 migration sweep on HPC

This sweep uses the **three motility grids from Section 2** and the **Section 3 cell model**. By default it collects 1,000 killer observations at each of 1,000 parameter combinations. Every simulation gets an independent starting layout. The simulator, exact grid, and pinned Python requirements are included; no notebook or Bayesian software is needed on a compute node.

## Experiment and workload

Edit [sweep_config.json](sweep_config.json) before packing the bundle. The runner and both Imperial submission commands use this file automatically:

| JSON key | What to edit |
| --- | --- |
| `grid.alpha`, `grid.sigma_mu`, `grid.sigma_r` | Lists of killer polarity decay, polarity noise and translational noise. Each combination runs once per replicate. These lists override the corresponding killer entries in `simulation.motility`. |
| `cells_per_condition`, `base_seed` | Number of pooled killer observations per condition and base seed for the replicate layouts. |
| `simulation` | Fixed settings including `n_killers`, `n_targets`, `duration`, `output.record_every`, domain, motility, mechanics and cytotoxicity. |

For example, changing `cells_per_condition` from 1000 to 100 gives two replicates per condition when `n_killers` is 50. Use lists of length one to hold a grid axis fixed. Explicit runner flags override JSON values for a single invocation; `--workers` sets concurrency and must fit the CPU allocation. The smoke preset uses its own small grid, population, duration and observation count. The table below lists the defaults shipped with this bundle.

| Option | Default | Meaning |
| --- | --- | --- |
| `--alpha` | 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3 | Killer polarity decay |
| `--sigma-mu` | 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.5 | Killer polarity noise |
| `--sigma-r` | 0, 1, 2, 5, 10, 15, 20, 30, 40, 50 | Killer translational noise |
| `--cells` | **1000** | Pooled killer observations **per combination** |
| `--killers-per-run`, `--targets-per-run` | **50, 200** | Actual cells in each replicate |
| `--duration` | **100** | Exposure in model time units |
| `--record-every` | **1** | Cell snapshots at every adaptive step, including time zero and the final frame |
| `--seed` | 42 | Base seed for independent replicate seeds |
| `--workers` | 1 | Concurrent simulations on one node; match to requested CPUs |

The supplied grid matches the archived Section 2 10 × 10 × 10 migration sweep. Speed stays fixed at **175** for killers. The confined 2,400 × 2,400 domain, radii, separation factor, target motility, mechanics and cytotoxicity follow the Section 3 notebook. Section 2 reused the exact starting coordinates across seeds. Here, each condition and replicate draws new coordinates from the same placement rule.

The default is **1,000 conditions × 20 independently seeded simulations = 20,000 simulations**, producing **1,000,000 pooled killer observations**. A different `--cells` still works: e.g. `--cells 1025` needs 21 replicates per condition. Only the first 25 killer IDs of the last replicate enter its pooled table; all 50 killers, all targets and their full histories remain in that replicate. Zero-kill cells count toward the target.

A replicate's seed is keyed by the base seed, the actual three parameter values and its one-based replicate number. Reordering or splitting the grid, changing the number of workers, or requesting more cells preserves overlapping replicates. All planned seeds are saved once in `data/run_seeds.json`, in grid order with replicate varying fastest; each replicate also saves its own seed. Keep the same base seed across submissions belonging to the same sweep.

## Update the bundle already on Imperial

On your **Mac**, after editing the JSON, rebuild the code-only archive and copy it to your existing Imperial project. Use the project's `imperial` SSH alias; if you have no alias, substitute `YOUR_USERNAME@login.cx3.hpc.imperial.ac.uk`. Connect from the college network or Unified Access ([Imperial SSH guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/getting-started/using-ssh/)).

```bash
cd /Users/marsian/PhD_LifeSciRes/MantiShrimp/paper/section_3/simulation_sweep
python3 pack_migration_sweep.py
scp migration_sweep-hpc.tar.gz imperial:PhD_lifeSci/abm_bayesian/
ssh imperial
```

On the **Imperial login node**, unpack into a fresh code directory for each revision. Leave it unchanged while its jobs are queued or running. The archive excludes virtual environments, trajectories and results.

```bash
cd ~/PhD_lifeSci/abm_bayesian
release=$(mktemp -d "$PWD/migration_sweep_XXXXXX")
tar -xzf migration_sweep-hpc.tar.gz -C "$release" --strip-components=1
cd "$release" && sha256sum -c SHA256SUMS
```

After all checksums say `OK`, reuse the existing Linux environment. If it is unavailable, create one with Python **3.10–3.12** (the example uses your Miniforge install). No activation is required.

```bash
if [ -x ../grid_10x10x10/.venv/bin/python ]; then
  ln -s ../grid_10x10x10/.venv .venv
else
  ~/miniforge3/bin/python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
fi
bash run_sweep.sh --dry-run --workers 8
```

With the supplied JSON the preview says **`1000 conditions x 20 simulations = 20000 simulations; 1000 observations/condition`** and **`50 killers + 200 targets, duration=100`**. After an edit, check the grid, counts, duration, stride and seed against your settings. This command writes no simulation data and submits no jobs.

## Submit with your bsub wrapper

Use `python ~/bin/bsub` from the new release directory on the login node. As in Section 2, the wrapper uses `-n` for job name, `-p` for cores, `-m` for total GB of RAM and `-t` for walltime. Each worker runs a separate simulation on one compute node and uses one numerical-library thread.

```bash
# Tiny end-to-end check: two replicates with 2 killers and 3 targets, duration 0.08.
python ~/bin/bsub -n s3g_smoke -p 2 -m 4 -t 00:10:00 \
  bash "$PWD/run_sweep.sh" --smoke-test --workers 2

# After the smoke job succeeds: one full-size, full-duration replicate at each of 8 grid corners.
python ~/bin/bsub -n s3g_pilot -p 8 -m 16 -t 02:00:00 \
  bash "$PWD/run_sweep.sh" --pilot --workers 8
```

**Size the storage before submitting production.** At the default timestep cap (0.04), each replicate has *at least* 2,501 frames with 250 cells each. The full sweep therefore has at least **12,505,000,000 cell-state rows**; adaptive timesteps usually give many more. The old 30 GiB estimate and the old 4-hour job request applied to a much smaller experiment.

One full-duration local replicate at `alpha=1.5, sigma_mu=0.8, sigma_r=5` produced 24,809 integration steps, 6,202,500 cell records and 1,718 events. Its replicate directory used **297.6 MiB**. At that one condition's rate, 20,000 replicates would use **about 5.7 TiB**. This is a scale example, not a prediction for the grid. The measured dataset is under `outputs/grid10_validation/` locally and is excluded from the transfer archive.

The scheduler log prints the exact run directory. Check `quota`, `du -sh runs/PILOT_RUN/data` and, after the pilot exits, `qstat -fx JOB_ID` for peak memory, walltime and exit status. Multiplying the eight-replicate pilot's disk size by **2,500** gives a rough projection for 20,000 replicates; leave headroom for different parameters and seeds. The eight corners are not a representative sample of all conditions. See [Imperial's job sizing guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/job-sizing-guidance/) and [quota guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/rds/managing/disk-space/).

The default output is `runs/run_<UTC timestamp>_<unique suffix>/`. To use a persistent shared project filesystem, pass `env SWEEP_RUNS_DIR=/your/shared/path` **immediately before** `bash` in the submitted command. The filesystem must support POSIX locks and atomic renames. Keep completed trajectories on persistent storage.

On a native IBM LSF cluster, the pilot equivalent is `bsub -J s3g_pilot -n 8 -R 'span[hosts=1]' -W 2:00 bash "$PWD/run_sweep.sh" --pilot --workers 8`. Use your site's memory and queue options. Imperial's custom PBS wrapper uses the syntax above.

## Production: run the grid in smaller jobs

On the Imperial login node, from the new release directory, submit to a fresh results directory. This example uses the unique release name:

```bash
bash submit_full_sweep.sh --batch "${EPHEMERAL:?}/$(basename "$PWD")"
qstat -u "$USER"
```

The launcher saves `sweep_config.json` and `slices.tsv` in the batch directory. Each `(alpha, sigma_mu)` pair gets one job covering all configured `sigma_r` values. The supplied grid submits 100 jobs, each requesting eight cores, 8 GB RAM and eight hours. Each slice has a separate output directory. Job IDs go into `submitted.tsv`; submission stops on a missing ID or an existing batch directory. Without `--batch`, the launcher uses the original `$EPHEMERAL/section3_grid10` path. A new batch name also keeps its scheduler logs separate from the original batch. The separate inference workflow expects the original production grid and its observation counts.

Keep the code and virtual environment in Home. Copy the completed data to durable storage as jobs finish: [Imperial's ephemeral storage policy](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/getting-started/data-management-on-hpc/). For a different output filesystem, pass its path with `--batch`.

**Recover the older Imperial CPU-check failure.** If PBS granted eight CPUs but the old stderr says `Sweep error: --workers 8 exceeds the 1 CPUs reported by NCPUS`, the worker check stopped before creating the run directory. The fixed submitters pass their actual `-p` request to the runner; it also checks explicit scheduler totals and, in Linux PBS jobs, the CPU affinity mask. It ignores bare `NCPUS`, which did not match this job's allocation.

For this recovery install the **whole fixed archive** in a new code directory and link its `.venv` to the existing environment. Leave the original batch, logs and source intact. In the fixed directory, run `bash submit_full_sweep.sh --retry-cpu 001` first. After slice 001 publishes one complete replicate, `bash submit_full_sweep.sh --retry-cpu all` checks the other receipts in one PBS query. Only finished jobs with exit code 1, the matching job name and exact error in `~/logs`, and no slice directory are eligible. Queued, running and successful jobs are left alone. Rerun the same command later if other original jobs had not yet finished. Retries keep the original data paths, use names `s3r_NNN` to preserve the old logs, and record new IDs in `retried.tsv`. Each retry claims its slice directory before submission. If no job ID is returned, check PBS before attempting a manual retry; an empty slice directory alone does not mean a job was accepted.

Omitting all grid flags runs the entire grid in one invocation. For Imperial, split by `(alpha, sigma_mu)` so one job handles **10 sigma_r values × 20 replicates = 200 simulations**. This bounds the work and the data to verify on a restart. An example for one slice, after measuring your pilot:

```bash
python ~/bin/bsub -n s3g_one -p 8 -m 16 -t 12:00:00 \
  bash "$PWD/run_sweep.sh" --alpha 1.5 --sigma-mu 0.8 --workers 8
```

To cover all **100 slices** once, use the following instead of the single-slice example. Choose a fresh group directory on storage with the measured capacity, and adjust the per-job memory and walltime for your pilot. The example reads the actual grid file rather than retyping its values.

```bash
# Set BATCH to a new directory on your allocated results filesystem.
BATCH=/absolute/path/to/shared/project/section3_grid10
mkdir "$BATCH" && .venv/bin/python - "$BATCH/slices.tsv" <<'PY'
import itertools, json, sys
from pathlib import Path
grid = json.loads(Path("sweep_config.json").read_text())["grid"]
with open(sys.argv[1], "x") as out:
    for i, (alpha, mu) in enumerate(itertools.product(grid["alpha"], grid["sigma_mu"]), 1):
        print(f"{i:03d}", alpha, mu, sep="\t", file=out)
PY
```

After checking `wc -l "$BATCH/slices.tsv"` reports 100, submit the listed jobs:

```bash
while read -r i alpha mu; do
  python ~/bin/bsub -n "s3g_$i" -p 8 -m 16 -t 12:00:00 \
    env "SWEEP_RUNS_DIR=$BATCH/$i" bash "$PWD/run_sweep.sh" \
    --alpha "$alpha" --sigma-mu "$mu" --workers 8 || break
done < "$BATCH/slices.tsv"
```

Each slice has its own run log, manifest, checksums and `data/summary.csv`; jobs never write into each other's dataset. Do not resubmit the whole list to restart one slice. Resume the failed run using its printed directory. If a submission fails before a job ID is issued, submit only the still-unsubmitted rows. For a combined catalog after downloading a batch, check both **all 1,000 parameter triples** and their observation counts:

```python
from itertools import product
import json
from pathlib import Path
import pandas as pd

batch = Path("/path/to/downloaded/section3_grid10")
axes = ["alpha", "sigma_mu", "sigma_r"]
settings = json.loads(next(batch.glob("*/run_*/source/sweep_config.json")).read_text())
grid = settings["grid"]
catalogs = []
for path in sorted(batch.glob("*/run_*/data/summary.csv")):
    assert json.loads((path.parent / "manifest.json").read_text())["status"] == "complete"
    catalogs.append(pd.read_csv(path).assign(dataset_dir=path.parent))
catalog = pd.concat(catalogs, ignore_index=True)
triples = list(catalog[axes].itertuples(index=False, name=None))
assert len(triples) == len(set(triples)) and set(triples) == set(product(*(grid[k] for k in axes)))
assert catalog.n_observations.eq(settings["cells_per_condition"]).all()  # unless --cells was overridden
# For any row: read pd.read_csv(row.dataset_dir / row.kills_data_path).
```

## What is on disk

```text
runs/run_<...>/
  run.log, environment.txt, source/        # invocation and job ID, installed packages, executed code
  data/
    manifest.json, run_seeds.json         # settings, versions, source hashes, progress; planned seeds in grid order
    summary.csv, SHA256SUMS               # catalog in grid order; transfer checksums for all data tables
    condition_0001_alpha_.../
      config.json, runs_summary.csv, kills_data.csv
      runs/run_0001/
        config.json, summary.json, SHA256SUMS
        kills_data.csv, final_cells.csv
        steps.csv.gz, snapshots.csv.gz, events.csv.gz, pair_damage.csv.gz
```

| Replicate file | Contents |
| --- | --- |
| `steps.csv.gz` | Every integration step: step index, actual simulation time, step length `dt`, surviving targets, bound synapses and productive synapses. Row zero is the initial state (`dt=0`). |
| `snapshots.csv.gz` | One row per cell per recorded frame: step, time, cell type and local ID, x/y, polarity x/y, alive flag, cell state, death factor, synapse partner IDs, kill probability and primary killer. At the default stride all steps are present; the first and last frames are always included. |
| `events.csv.gz` | All contact starts/ends, synapse formations/ends and target kills/deaths: step, time, event, killer ID, target ID, value and reason. Ties keep emission order, including events at time zero. Formation value 1/0 marks productive/nonproductive synapses. A run with no events still has a header. |
| `pair_damage.csv.gz` | At each step with nonzero damage: killer and target IDs, the increment and the cumulative contribution of that pair. Missing pairs have zero increment; carry the previous cumulative value forward (initially zero). This is damage delivered before any recovery or threshold clipping. |
| `final_cells.csv`, `kills_data.csv` | The final frame and all killer counts for this replicate. The small count table keeps the notebook columns `simulation, seed, killer_id, kills, exposure`. |
| `config.json`, `summary.json`, `SHA256SUMS` | Exact seeded config, final statistics, step/frame/event counts, and SHA-256 for every data file and the summary. |

Snapshots describe the initial state and then the state **after** an integration step. Bond transitions at the start of the *next* step can share the preceding snapshot's timestamp. Use the stored time and event order; fixed time intervals or interpolation would discard this distinction. One death emits both `target_killed` and `target_died`; count only `target_killed` when reconstructing kills. A cell's identity is scoped to its condition, simulation, cell type, and local ID.

## Resume and retrieve

Each worker streams its history to a hidden `.run_XXXX.partial` directory, closes the files, writes checksums, and renames the whole directory to publish the completed replicate. Only the parent writes pooled tables, in grid and replicate order. New launches always get new folders.

If a job reaches walltime or fails, wait until it has **stopped**, then submit the same launcher with its run directory. Use the name printed in the scheduler log. You may change the worker count:

```bash
RUN=/absolute/path/to/the/failed/run_DIRECTORY
python ~/bin/bsub -n s3g_resume -p 8 -m 16 -t 12:00:00 \
  bash "$PWD/run_sweep.sh" --resume "$RUN" --workers 8
```

Resume uses that run's archived source, config and seeds. It verifies each committed replicate against its checksums and rebuilds the pooled tables. A partial replicate restarts at time zero with its original seed. No simulation is repeated when all replicates are intact. A checksum error stops the job and identifies the file: restore the damaged replicate from a good copy, or move its whole `run_XXXX` directory aside before resubmitting to regenerate it. A second writer to the same dataset is refused. A hard scheduler kill may leave the manifest marked `running`; resume inspects the files themselves.

Success means `data/manifest.json` says `"status": "complete"` and the launcher logged `Finished:`. From your **local** project directory, retrieve the chosen run, including its source and environment:

```bash
RUN=run_REPLACE_WITH_YOUR_RUN
DEST=paper/section_3/simulation_sweep/migration_sweep/runs
mkdir -p "$DEST"
RELEASE=migration_sweep_REPLACE_WITH_YOUR_RELEASE
rsync -av --partial "imperial:PhD_lifeSci/abm_bayesian/$RELEASE/runs/$RUN/" "$DEST/$RUN/"
# Verify every expected table, including entire replicates, after transfer (Mac).
(cd "$DEST/$RUN/data" && shasum -a 256 -c SHA256SUMS)
```

For a batch on project storage, substitute its remote absolute path (including the slice number) for the default `runs/$RUN` source. Check transfer capacity before copying the full grid.

## Read a trajectory or run count-model inference

After the existing imports in the Section 3 notebook:

```python
import json
from pathlib import Path
import pandas as pd

data = SECTION / "simulation_sweep/migration_sweep/runs/run_REPLACE_WITH_YOUR_RUN/data"
assert json.loads((data / "manifest.json").read_text())["status"] == "complete"
catalog = pd.read_csv(data / "summary.csv")
condition = catalog.iloc[0]              # or select by alpha, sigma_mu and sigma_r
pooled = pd.read_csv(data / condition.kills_data_path)
counts = pooled["kills"].to_numpy(dtype=int)
assert pooled["exposure"].nunique() == 1
exposure = float(pooled["exposure"].iloc[0])
condition_dir = (data / condition.kills_data_path).parent
OUT = condition_dir / "inference"
OUT.mkdir(exist_ok=True)

runs = pd.read_csv(condition_dir / "runs_summary.csv")
run = condition_dir / runs.iloc[0].run_path
steps = pd.read_csv(run / "steps.csv.gz", float_precision="round_trip")
events = pd.read_csv(run / "events.csv.gz", float_precision="round_trip")
kills = events.loc[events.event.eq("target_killed")].groupby("step").size()
steps["cumulative_kills"] = kills.reindex(steps.step, fill_value=0).cumsum().to_numpy()
# Example trajectory: all states for killer 0 without loading the entire cell table.
chunks = pd.read_csv(run / "snapshots.csv.gz", chunksize=100_000, float_precision="round_trip")
killer0 = pd.concat([c[(c.cell_type == "killer") & (c.cell_id == 0)] for c in chunks])
```

Run the notebook's inference cells using `counts` and `exposure` (for example, `cih.inference_homo(counts, exposure, random_seed=42)`). Each condition has its own inference directory. The animation cell expects a live result; use the saved cell trajectory for analysis after transfer.

The older 3 × 3 runs (including `runs/local_pilot/`) keep their original settings and counts. Their third parameter was speed, not translational noise. Do not merge them into a new grid or use their sizes to plan this sweep. To resume an old run, use its archived source via the shell launcher's `--resume` command. The new runner uses manifest schema 3.

For direct local use, `python run_sweep.py --smoke-test --output-dir NEW_DIRECTORY` writes the same dataset layout without the HPC source archive or log. Use `python run_sweep.py --resume NEW_DIRECTORY` to recover it. To run the regression tests, install pytest in a development environment and run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q test_run_sweep.py`. Pytest is not a cluster runtime dependency.
