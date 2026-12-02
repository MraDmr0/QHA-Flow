# Getting started

## Requirements

- Python ≥ 3.10 with numpy, ase, phonopy, pyyaml and matplotlib (installed by pip).
- Quantum ESPRESSO `pw.x` on the compute nodes. DFT jobs do not need Python.
- SLURM (`sbatch`, `squeue`, `scancel`). Alternatively, the `local` executor runs everything sequentially, which is handy for tests and small systems.
- Only if needed: python-sscha and cellconstructor (`sscha` backend), pyzfs or another program for the observable. They can live in separate conda environments, see [03_configuration.md](03_configuration.md#environments).

## Installation

```bash
conda create -n phonopy python=3.11
conda activate phonopy
git clone [<repository-url>](https://github.com/MraDmr0/QHA-Flow.git) qhaflow      # or: tar -xzf qhaflow.tar.gz
pip install -e ./qhaflow
qhaflow stages                          # check: lists the stages
```

`-e` installs in *editable* mode, so changes to the sources take effect immediately. Without it, every change or update needs `pip install --force-reinstall --no-deps ./qhaflow`.

## First project

```bash
mkdir my_run && cd my_run
qhaflow init                       # creates qhaflow.yaml and 00_input/
cp /path/to/pw.in 00_input/pw.in   # complete pw.x input
```

`00_input/pw.in` is a regular pw.x input with namelists, `ATOMIC_SPECIES`, `K_POINTS`, cell and positions. It is the template from which every input is generated. qhaflow only changes what each calculation needs (`calculation`, structure, `outdir`, ...) plus the overrides you set in the config. A relative `pseudo_dir` is interpreted relative to the folder of `pw.in`.

Then edit `qhaflow.yaml`. The bare minimum is:

1. `qe.command`: how to launch pw.x on your nodes;
2. `slurm.profiles.dft`: account, partition, resources, QE modules;
3. `slurm.profiles.driver`: a light serial job, with the environment where qhaflow is installed;
4. `volumes`, `phonons`, `temperatures`, `ensemble`, `observable` for your system.

`examples/nv_diamond/qhaflow.yaml` is a complete config for the NV⁻ center on the Leonardo cluster.

## Running

```bash
qhaflow run --dry-run    # prepares inputs and sbatch scripts, submits nothing
qhaflow run              # submits; the workflow then proceeds by itself
qhaflow status           # progress
```

Before the real run, use the dry run to check:

- one generated `pw.in`, for example `01_relax/pw.in`;
- the `run.sh` in the same folder;
- the scripts in `.qhaflow/scripts/`.

After `qhaflow run` there is nothing else to do. Every batch of calculations is followed by a *driver* job that calls `qhaflow run` again to collect the results and move on. The overall log is `.qhaflow/qhaflow.log`.

## Commands

| command | effect |
|---|---|
| `qhaflow init [DIR]` | creates the starting config and `00_input/` |
| `qhaflow run` | advances the workflow to the end |
| `qhaflow run --until STAGE` | stops after STAGE |
| `qhaflow run --dry-run` | prepares without submitting |
| `qhaflow run --from STAGE` | starts from STAGE, reusing results already on disk |
| `qhaflow run --retry-failed` | retries a failed stage after you have fixed the cause |
| `qhaflow status` | state of each stage, finished/total tasks, jobs in the queue |
| `qhaflow prepare STAGE` | regenerates the inputs of a stage (finished tasks are left untouched) |
| `qhaflow collect STAGE [--force]` | redoes the post-processing of a stage |
| `qhaflow reset STAGE` | forgets STAGE and the following ones in the state (folders are kept) |
| `qhaflow stages` | lists the stages |

The config is given with `-c file.yaml`, before or after the command. The default is `qhaflow.yaml` in the current folder.
