# Section 3: Bayesian inference for the migration sweep

This folder analyzes the completed `section3_grid10` simulation sweep. It reads the saved event histories once, infers parameters for the four models from `synthetic_data_inference.ipynb`, and maps the best-supported model at each observation time. It does not rerun the simulations. At the default **25, 50 and 100 minutes**, the full grid has **3,000 comparisons, 12,000 inferences and 30 map panels**.

## 1. Copy to Imperial

On the **Mac**, using the same SSH alias as the simulation sweep:

```bash
scp /Users/marsian/PhD_LifeSciRes/MantiShrimp/paper/section_3/inference-hpc.tar.gz \
  imperial:PhD_lifeSci/abm_bayesian/
```

In the **Imperial login terminal** (first installation):

```bash
cd ~/PhD_lifeSci/abm_bayesian
tar -xzf inference-hpc.tar.gz
cd inference
sha256sum -c SHA256SUMS
~/miniforge3/bin/python --version     # use Python 3.12
~/miniforge3/bin/python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
command -v g++                      # PyTensor needs a C++ compiler on compute nodes
bash submit_inference.sh prepare
```

Use this venv, separate from the simulation venv. The submission command calls **your `~/bin/bsub` wrapper** and prints its PBS job ID. Use `qstat -u "$USER"` for the queue and `~/logs/<printed-job-name>_err.log` for errors.

### Update an existing Imperial installation

On the Mac, use a different archive name on Imperial so the original release remains available:

```bash
scp /Users/marsian/PhD_LifeSciRes/MantiShrimp/paper/section_3/inference-hpc.tar.gz \
  imperial:PhD_lifeSci/abm_bayesian/inference-update.tar.gz
```

When the earlier inference and map jobs have finished, run this in the Imperial terminal:

```bash
cd ~/PhD_lifeSci/abm_bayesian
tar -xzf inference-update.tar.gz && cd inference && sha256sum -c SHA256SUMS && rm -f -- fit_models.py __pycache__/fit_models.*.pyc
.venv/bin/python infer_models.py rename-records --output work/analysis_25_50_100
bash submit_inference.sh status
```

The archive contains only release files. The rename command verifies the completed analysis against its original plan before changing metadata filenames; it is safe to repeat. The original plan, posterior samples, summaries, `work/` and `.venv/` stay in place. No jobs or simulations are needed to update.

### Tune the Bayesian sampler

Edit **`sampler_settings.json`** beside `infer_models.py` before starting a **new** analysis. Its five keys are `draws` (SMC particles per chain), `chains`, `cores` (also the PBS CPU request), `threshold` (SMC tempering threshold), and `correlation_threshold` (SMC mutation stopping threshold). Use integer counts, `draws >= 2`, `1 <= cores <= chains` and thresholds strictly between 0 and 1. The batch and synthetic notebook read this file; the run plan records the exact settings used. The diagnostics notebook's R-hat and ESS cutoffs are separate review criteria and do not change the sampler.

On Imperial, `nano sampler_settings.json` edits the installed copy. For a new run at the same times, use a new label; the launcher reuses prepared inputs without mixing posteriors. For example, run `bash submit_inference.sh pilot --name smc2`, then pass `--name smc2` to `status`, `full` and `maps`. Results go under `work/analysis_25_50_100_smc2/`. Without a label, `status` still shows the original analysis.

## 2. Run the inferences and make the maps

Run these on the **login node**, in `~/PhD_lifeSci/abm_bayesian/inference`. The usual route times one condition first:

```bash
bash submit_inference.sh status   # "Counts ready" after prepare
bash submit_inference.sh pilot    # one real condition, all three times, all four models
# Once status says "Pilot complete":
bash submit_inference.sh full
# Once status says "12,000/12,000 inferences" and "1,000/1,000 conditions complete":
bash submit_inference.sh maps
bash submit_inference.sh status   # "Maps ready" after the plotting job
```

**To skip the pilot and start with one job**, use a new name once `work/inputs/catalog.json` exists:

```bash
bash submit_inference.sh full --skip-pilot --name smc100k --through-batch 1 --walltime 72:00:00 --memory 32
bash submit_inference.sh status --name smc100k
# After checking that condition, change --through-batch to 5 to submit batches 2–5.
# When status reports 12,000/12,000:
bash submit_inference.sh maps --name smc100k
```

This plans one job per condition, including point 454. `--through-batch N` considers only batches 1 to N; repeating the same limit skips confirmed submissions. Increase N when ready for more. Without the limit the launcher submits all remaining jobs through `~/bin/bsub`. Each job runs four models at each of the three cutoffs. The sampler settings come from the JSON; the name is only a label. If a separate pilot was already queued for that label, let it finish before submitting the rest. Use `full --retry` with the same name, limit and resource options for jobs that finished with missing results.

Check `quota` **before** submitting. At six chains the full grid's posterior parameter arrays alone total about 173 GB at 100,000 draws, or 864 GB at 500,000 draws, before compression. Measure the first condition's actual disk usage, memory and walltime before scaling. To keep a new run on a larger **project allocation** and reuse the prepared counts, set `INFERENCE_WORK` to a new directory there, run `mkdir -p "$INFERENCE_WORK"` and then `ln -s "$PWD/work/inputs" "$INFERENCE_WORK/inputs"` once from this folder. Export the same `INFERENCE_WORK` for submission, status and maps in every shell.

If the preparation job has left the queue, `qstat -xf JOB_ID` shows its `Exit_status`. From this folder, `ls -lh "${INFERENCE_WORK:-$PWD/work}/inputs/catalog.json"` checks its output without starting Python. Preparation publishes that file only after checking all the input counts. With exit status 0 and the catalog present, run `pilot`. Otherwise, inspect `~/logs/<printed-job-name>_err.log` before retrying. Interrupting `status` with Ctrl-C only stops the display on the login node.

The pilot uses point 454 (α=1.5, σμ=0.8, σr=5). Its results count towards the full run. Each inference job starts with **6 CPUs, 16 GB total, 8 hours**, runs one model at a time and uses the six CPUs for six SMC chains. Numerical libraries use one thread per chain. The pilot measures the time for one condition at all requested cutoffs. The launcher groups 1–10 conditions per job, budgeting twice the pilot time per condition plus 10 minutes for job startup. Slow conditions can still exceed the limit. Preparation uses 1 CPU/4 GB/8h; plotting uses 1 CPU/4 GB/1h. These are starting requests; compare the pilot's actual walltime and peak memory before scaling:

```bash
# Substitute the pilot job ID printed by the launcher:
qstat -xf JOB_ID | grep -E 'resources_used.(walltime|mem) =|Exit_status ='
# Optional, in place of the normal full command:
bash submit_inference.sh full --walltime 12:00:00 --memory 16
```

[Imperial CX3 job sizing](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/job-sizing-guidance/) describes queues and limits. If a job fails or times out, correct the cause and repeat **that stage** with `--retry`, e.g. `bash submit_inference.sh full --retry --walltime 12:00:00`. It checks the former job is finished in PBS, reuses completed model files and retries the unfinished work. Running the normal command twice does not submit the same job twice. If a wrapper call stops before returning a job ID, the ledger records `PENDING`: check `qstat -x -u "$USER"` and the wrapper logs for the printed name. If the job exists, append its tag and ID (tab separated) to the indicated `submitted.tsv`; remove an unresolved entry only after verifying no job was submitted. The launcher does not guess when PBS history is unavailable.

**To try other exposures**, reuse the prepared timestamps. Pass the same `--times` to every subsequent stage; each set gets its own results folder. Decimal minutes are allowed, from above 0 up to the saved assay duration of 100.

```bash
bash submit_inference.sh pilot  --times 10 30 75
# After that pilot finishes:
bash submit_inference.sh full   --times 10 30 75
bash submit_inference.sh status --times 10 30 75
# After the full run:
bash submit_inference.sh maps   --times 10 30 75
```

## 3. Find and read the results

By default the large simulation trajectories stay in **Ephemeral**, at `${EPHEMERAL}/section3_grid10`. The compact kill histories, inferences and maps go in **Home**, under `~/PhD_lifeSci/abm_bayesian/inference/work/`. Run `quota` before the full run; `du -sh work/inputs work/analysis_25_50_100/p0454` measures the prepared inputs and one condition's full posterior output. Multiply the latter by 1,000 for a rough production size. To use a different persistent allocation, set `export INFERENCE_WORK=/path/to/your/project/inference_work` before the first stage and in each new shell. Preparation retains all credited kill timestamps for the pooled cells; it is **not** a backup of the cell trajectories.

| File inside `work/analysis_25_50_100/` | Contents |
|---|---|
| `maps/model_maps.pdf` | One page per cutoff. Each page shows α (x) × σμ (y), with one panel for each of ten σr levels. Axes mark the sampled values; spacing is categorical. |
| `maps/models_25min.png`, etc. | The same figures as individual images. Four colors identify the four models. Circles mark Bayes factor <3 against the runner-up. |
| `maps/best_models.csv` | One row per condition/time: winner, runner-up, log₁₀ Bayes factor, cell count, zero-kill count and total kills. |
| `maps/model_evidence.csv` | All four log-evidence estimates, relative log₁₀ Bayes factors, chain-based Monte Carlo standard errors, seeds and inference times. |
| `plan.json` | Grid points with source paths and checksums, cutoffs, priors, sampler settings, base seed, code hashes and software versions. |
| `p0454/t25/counts.csv.gz` | Example actual model input: one row per killer, with replicate, seed, killer ID, count and exposure. |
| `p0454/t25/hetero3/` | Example model result: `posterior.nc`, `summary.csv`, `infer.json` (one final log evidence per chain). |

To download the finished migration maps, evidence tables and analysis plan, run this on the **Mac** from the project checkout. The script keeps the HPC exports in `maps/` and draws labeled PDF and PNG copies alongside that folder from the saved winner table.

```bash
conda activate abm
bash /Users/marsian/PhD_LifeSciRes/MantiShrimp/paper/section_3/simulation_sweep/download_migration_maps.sh
```

The local PDF is `paper/section_3/simulation_sweep/migration_sweep/outputs/inference_25_50_100/migration_sweep_model_maps.pdf`. No posterior files or raw trajectories are transferred.

To bring back the **12,000 ArviZ parameter summaries** as well, run this from a Mac terminal (no conda activation needed):

```bash
bash /Users/marsian/PhD_LifeSciRes/MantiShrimp/paper/section_3/simulation_sweep/download_migration_summaries.sh
```

The script downloads only the expected `summary.csv` files and checks that each is present and nonempty. It preserves the HPC layout beside the local maps, e.g. `inference_25_50_100/p0454/t25/hetero3/summary.csv`.

## What is inferred

Preparation verifies the simulation manifests and SHA-256 hashes of the files it reads. Each condition contributes the exact saved pooled roster: normally 20 independent replicates × 50 killers. At cutoff **T**, each of those 1,000 cells contributes its count of attributed `target_killed` events at time **≤ T**, including events exactly at T. Zero-kill cells stay in the sample. The likelihood uses exposure **T minutes**. A second `target_died` record for the same target does not add another kill. The reconstructed endpoint must match the saved final count for **every killer**. No time interpolation, endpoint scaling, or position snapshots enter the inference.

| Notebook model | Population of effective kill rates |
|---|---|
| `homo` | One common rate; Poisson counts. |
| `Z2P` | Inactive cells plus an active population with one common rate. |
| `Dis2P` | Active-cell rates follow a Gamma distribution. |
| `hetero3` | Inactive cells plus Gamma-distributed active-cell rates. |

The batch calls the notebook's four PyMC model functions with the settings from `sampler_settings.json`. For a completed run, read `sampling` in its `plan.json` to see the draws, chains, cores and both SMC thresholds actually used. The log₁₀ rate prior is Uniform(−5, 2), the zero-fraction prior is Beta(1, 1) where applicable, and the rate SD prior is HalfNormal(3) where applicable. Like the notebook it starts without a fixed seed by default; the launcher records the realized base seed and derives a repeatable seed per inference so scheduling and restarts do not change an inference's seed. The saved NetCDF omits the large optional pointwise log-likelihood arrays; the model likelihoods, posterior samples and SMC evidence calculation are unchanged.

The winner has the **largest mean of the final per-chain natural-log marginal likelihoods**, the same estimator as the notebook. The plotted strength is (winner's log evidence − runner-up's) / ln(10). A ring means a lead of less than log₁₀(3); an exact tie is shown separately. Final maps require all four models everywhere. For a preview on a compute node, `bash run_job.sh maps --output work/analysis_25_50_100 --partial` writes a separate `maps_partial/` with unfinished tiles in gray.

These are cumulative observations: the 25-minute events also occur in the 50- and 100-minute windows. Do not multiply evidence across times or interpret the three maps as independent replicates. The likelihood retains the notebook's assumption of independent cell counts within an exposure; killers in the same simulation share targets. A winning model describes the count distribution and does not establish a biological mechanism.

## Notebooks and local verification

`migration_infer_diagnostics.ipynb` scans every saved `summary.csv` for R-hat, bulk ESS and tail ESS. Run it from this folder. It locates `work/analysis_25_50_100/` on Imperial or the downloaded migration summaries in the Mac checkout. To inspect a named run, set `RUN_DIR` in the first code cell. The notebook exports `infer_diagnostics.csv` alongside the condition and parameter tables.

`synthetic_data_inference.ipynb` matches the original Section 3 notebook's code; saved outputs are omitted from GitHub. Its simulation cells require the original full Mac checkout. For the portable workflow, `sweep_inference.ipynb` reads the prepared data, exact sampling plan and results without regenerating the ABM or using a Mac compiler path. The batch scripts do not require Jupyter. To open the companion in Jupyter, use an environment with the listed requirements and an IPython kernel.

```bash
.venv/bin/python -m unittest -v test_inference_sweep
```

With one complete local `run/data` available, the following optional **small-draw software check** runs all four models. Its estimates are not production results. Use an empty output path.

```bash
bash run_job.sh prepare --source /path/to/complete/run/data --output /tmp/s3-check/inputs
.venv/bin/python infer_models.py init --inputs /tmp/s3-check/inputs --output /tmp/s3-check/infer \
  --times 25 50 100 --draws 96 --chains 2 --cores 2 --seed 42
# Replace 454 with a point listed in /tmp/s3-check/inputs/catalog.json.
bash run_job.sh infer --output /tmp/s3-check/infer --points 454
bash run_job.sh maps --output /tmp/s3-check/infer
```

To rebuild the transfer file after a local edit, run `python paper/section_3/pack_inference.py` from the repository root.
