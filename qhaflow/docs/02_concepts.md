# Concepts

## Stages

The workflow is a sequence of seven stages. Each one depends on the results of the previous one.

| # | stage | what it does |
|---|---|---|
| 1 | `vc_relax` | vc-relax of the input structure, giving V_DFT |
| 2 | `volumes_relax` | fixed-cell relax on a grid of volumes around V_DFT, giving E(V) |
| 3 | `volumes_phonons` | finite-displacement phonons at each volume, giving F_vib(V, T) |
| 4 | `qha` | minimisation of F + PV, giving V(T, P) |
| 5 | `temperatures_relax` | relax of the internal coordinates at V(T, P) |
| 6 | `temperatures_phonons` | force constants at V(T, P) |
| 7 | `ensemble` | harmonic configurations at T, an SCF and the observable on each, then the average |

`qha` runs no DFT: it is post-processing only. All the other stages generate **tasks**, i.e. folders with a `pw.in` and a `run.sh`.

Each stage goes through three phases:

1. **prepare** creates folders and inputs and records the task list;
2. **execution**: unfinished tasks are submitted as job arrays;
3. **collect** reads the results, writes the files needed by the next stage and runs the checks. If a check gives an error, the stage is marked `failed` and the workflow stops.

Each stage is described in detail in [04_stages.md](04_stages.md).

## Folder layout

```
my_run/
├── qhaflow.yaml
├── 00_input/pw.in
├── 01_relax/                                 vc-relax
├── 02_volumes/
│   ├── eos_vol.dat                           E(V)
│   ├── state_points.json                     V(T, P) of the requested state points
│   ├── qha_P0GPa/                            QHA outputs for P = 0
│   └── vol_0.95/ ... vol_1.09/
│       ├── Relax/                            fixed-cell relax
│       └── Phonons/disp-000/ ...             SCFs with displaced atoms
├── 03_temperatures/
│   ├── observable_<name>_summary.json        final results
│   └── T_300_P_0/
│       ├── Relax/
│       ├── Phonons/disp-000/ ...
│       └── Ensemble/ensemble_1/conf_0001/ ...
└── .qhaflow/                                 state, logs, scripts (see below)
```

Volume folders are named after the scale factors V/V_DFT. State points are named `T_<T>_P_<P>` (K and GPa, without trailing zeros: `T_300_P_0`, `T_0_P_1.5`).

## Tasks

Every task folder contains:

- `pw.in`: generated input;
- `run.sh`: script that runs the task, i.e. `pw.x` plus the observable commands, if any;
- `pw.out`: pw.x output. Earlier attempts are kept as `pw.out.1`, `pw.out.2`, ...;
- `run.log`: output of `run.sh`, accumulated across attempts;
- `.qhaflow_done`: marker written at the end of `run.sh` only if every command succeeded.

`run.sh` exits immediately if it finds the marker. It runs with `set -e`, so a failing command stops the task without writing the marker. With `qe.cleanup_outdir` enabled, the `outdir` (wavefunctions) is deleted only after a complete success, except for the files listed in `qe.keep_in_outdir`.

A task is **finished** when `pw.out` has converged (see table). In the `ensemble` stage the marker is also required, because the observable must have succeeded as well.

| calculation | condition on `pw.out` |
|---|---|
| `scf` | `JOB DONE`, "convergence has been achieved", no "convergence NOT achieved" |
| `relax`, `vc-relax` | `JOB DONE`, "bfgs converged" and the "End final coordinates" block |

## Submission: job arrays and driver jobs

When a stage has tasks to run, `qhaflow run`:

1. writes a *manifest* with the folders of the unfinished tasks;
2. submits one or more **job arrays** (`qha-<stage>`), split into blocks of `max_array_size` and limited to `max_concurrent` simultaneous tasks. Each array element enters its folder and runs `bash run.sh >> run.log`;
3. submits a **driver job** (`qha-driver`) with `--dependency=afterany` on the arrays;
4. exits.

Once the arrays have ended, successfully or not, the driver runs `qhaflow run` again. At that point:

- if every task is finished, it collects the stage and moves to the next one (submitting new arrays and a new driver);
- if some tasks failed, it resubmits them (see [05_restarts_and_errors.md](05_restarts_and_errors.md));
- if jobs of this project are still in the queue, it does nothing.

No process sits waiting for the queue. The driver lasts seconds to minutes and can run on a serial partition. Submission is all-or-nothing: if `sbatch` rejects one of the arrays, the ones already accepted are cancelled with `scancel` and no attempts are counted.

## Workflow state

The `.qhaflow/` folder contains:

| file | content |
|---|---|
| `state.json` | state of each stage, attempts per task, last submitted jobs |
| `qhaflow.log` | log of every `qhaflow run` |
| `tasks/<stage>.txt` | task list of each stage |
| `tasks/*.manifest` | manifests of the submitted arrays |
| `scripts/` | generated sbatch scripts (arrays and drivers) |
| `logs/` | SLURM output of arrays (`qha-<stage>-<jobid>_<index>.out`) and drivers |
| `lock` | prevents two simultaneous `qhaflow run` on the same project |

A stage can be in one of these states:

| state | meaning |
|---|---|
| `pending` | not prepared yet |
| `prepared` | inputs ready, tasks running or to be submitted |
| `collected` | completed |
| `skipped` | skipped with `--from`; results on disk were adopted |
| `failed` | stopped by an error; the message is shown by `qhaflow status` |

The state can be deleted at any time (`rm -rf .qhaflow`, or `qhaflow reset STAGE`): finished tasks are recognised from their outputs and are not run again.
