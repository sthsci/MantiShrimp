# Section 3: simulation sweep and Bayesian inference

This folder contains the simulation sweep, count preparation, Bayesian inference,
and plotting scripts. Start here for a local check; the component READMEs describe
the full workloads and Imperial HPC setup.

| Location | Purpose |
| --- | --- |
| [simulation_sweep/migration_sweep/](simulation_sweep/migration_sweep/) | Sweep runner, bundled simulator source, configuration, tests and HPC launchers |
| [inference/](inference/) | Count preparation, four Bayesian models, inference, plotting, diagnostics and tests |
| [simulation_sweep/](simulation_sweep/) | Simulation packaging and result-download scripts |
| [pack_inference.py](pack_inference.py) | Build the inference archive for an HPC installation |

The workflow is `run_sweep.py` → saved simulation events → `prepare_counts.py`
→ `infer_models.py` → `plot_maps.py`. Simulation results, posterior samples,
figures, environments and compressed archives are excluded from Git.

## Installation

Use Python 3.12 on macOS or Linux. The scripts use Bash and POSIX file locking.
The two pipelines pin different NumPy and pandas versions, so create separate
environments. From the repository root:

```bash
cd paper/section_3
python3.12 -m venv simulation_sweep/migration_sweep/.venv
simulation_sweep/migration_sweep/.venv/bin/python -m pip install -r simulation_sweep/migration_sweep/requirements.txt
python3.12 -m venv inference/.venv
inference/.venv/bin/python -m pip install -r inference/requirements.txt
```

Inference also needs a working C++ compiler. `inference/run_job.sh` configures
PyTensor and selects the included compiler wrapper on macOS. The batch simulation
uses its bundled `src/mantishrimp/` and does not require installing the root package.

## Small local example

Run these commands from `paper/section_3/`. This runs two short simulations at
grid point 454 and then compares all four models at one exposure. It checks the
software only; the small population, short exposure and reduced sampler settings
are not suitable for interpreting the model comparison. Use a fresh output
directory for each attempt.

```bash
simulation_sweep/migration_sweep/.venv/bin/python simulation_sweep/migration_sweep/run_sweep.py \
  --alpha 1.5 --sigma-mu 0.8 --sigma-r 5 \
  --cells 3 --killers-per-run 2 --targets-per-run 3 \
  --duration 0.08 --workers 1 --output-dir outputs/example/data

inference/.venv/bin/python inference/prepare_counts.py \
  --source outputs/example/data --output outputs/example/inputs

inference/.venv/bin/python inference/infer_models.py init \
  --inputs outputs/example/inputs --output outputs/example/analysis \
  --times 0.08 --draws 96 --chains 2 --cores 1 --seed 42

bash inference/run_job.sh infer --output outputs/example/analysis --points 454
bash inference/run_job.sh maps --output outputs/example/analysis
```

For existing data, the preparation script accepts one complete simulation run's
`data/` directory or a complete `section3_grid10` batch. The full batch preparer
expects the supplied production grid and directory layout.

## Full runs and notebooks

Read the [simulation guide](simulation_sweep/migration_sweep/README.md) and
[inference guide](inference/README.md) before a full run. The supplied defaults
request 20,000 simulations and 100,000 sampler draws per chain with six chains.
The `submit_*` scripts expect Imperial PBS and the author's `~/bin/bsub` wrapper;
the download scripts expect the `imperial` SSH alias. Adapt these to your cluster.
The local example above does not require those submission or download scripts.

`inference/sweep_inference.ipynb` and `inference/migration_infer_diagnostics.ipynb`
inspect prepared inputs and saved results. Use Jupyter in the inference environment
and select the run, exposure and point you want to inspect.

Both copies of `synthetic_data_inference.ipynb` are retained as reference code.
They expect the full MantiShrimp checkout, additional notebook packages and the
original Mac compiler path. Use the batch scripts above for the standalone
workflow. Notebook outputs are omitted from the GitHub version.

## Checks

The simulation tests additionally require `pytest`. From each component folder,
run `.venv/bin/python -m pytest -q test_run_sweep.py` for simulation, or
`.venv/bin/python -m unittest -v test_inference_sweep` for inference.

Each component includes `SHA256SUMS`: use `shasum -a 256 -c SHA256SUMS` on macOS
or `sha256sum -c SHA256SUMS` on Linux. The packaging scripts regenerate these
manifests when building an HPC archive after source changes.
