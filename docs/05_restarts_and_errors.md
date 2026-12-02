# Restarts, errors and troubleshooting

## Failed tasks and automatic retries

A task that is not finished once its jobs have ended is resubmitted automatically, up to `max_retries` times. Before resubmitting it, qhaflow prepares it:

| kind of task | what happens on retry |
|---|---|
| phonon SCF | `pw.out` is moved to `pw.out.N` and the calculation starts again |
| relax / vc-relax | `pw.in` is rewritten from the last geometry found in `pw.out` (e.g. after a timeout); the old output becomes `pw.out.N` |
| ensemble configuration, SCF already converged | `pw.out` stays; if the `outdir` with the wavefunctions still exists, `pw.x` is not run again and only the observable is repeated |
| ensemble configuration, SCF not converged or `outdir` missing | same as a regular SCF |

On an ensemble retry, `run.sh` is rewritten with the current config. A fix to `observable` or `environments` therefore also applies to configurations that were already prepared.

If a task fails more than `max_retries + 1` times, the stage becomes `failed`. `qhaflow status` shows an example of a culprit task. Once the cause is fixed:

```bash
qhaflow run --retry-failed    # resets the attempts of the failed stage and tries again
```

`--retry-failed` also applies when the stage failed during collect (imaginary modes, V(T) at the edge, unreadable observable): the collect is repeated with the current config. You can, for example, widen the grid or change a tolerance and try again.

## Starting from an intermediate stage: `--from`

```bash
qhaflow run --from temperatures_relax
```

Earlier stages are marked `skipped` and their results are *adopted* from what is on disk. This works with qhaflow outputs, with `pw.out` files from QE runs launched by hand, and with the files of the original scripts (`QHA_Example`). Before starting, qhaflow checks that the starting stage has every file it needs; if something is missing, it lists the files and does nothing.

| skipped stage | what is looked for |
|---|---|
| `vc_relax` | `01_relax/relaxed.json`, or a converged `pw.out`, or `relaxed.out` / `pw.in` (taken as the relaxed structure) |
| `volumes_relax` | for each `vol_X/Relax`: `relaxed.json`, or `pw.out`, or `relaxed.out` in espresso-in format; plus `02_volumes/eos_vol.dat` (or the `pw.out` files to rebuild it) |
| `volumes_phonons` | `vol_X/Phonons/thermal_properties.yaml`; qhaflow folders whose SCFs are all finished but not yet collected are collected |
| `qha` | recomputed from `eos_vol.dat` + `thermal_properties.yaml` (a few seconds, so `state_points.json` follows the temperatures in the config); if those are missing, read from `volume-temperature.dat` |
| `temperatures_relax` | `T_<T>_P_<P>/Relax/relaxed.json` or `pw.out`, or the old `T_<T>/Relax/relaxed.out` |
| `temperatures_phonons` | `force_constants.npy` + `unitcell.json` (and the dynmat for sscha), or the old `T_<T>/Phonons` (see below) |

**Old temperature folders.** Folders of the original scripts (`T_0.0`, `T_300.0`, ...) are matched to state points with P = 0. From `T_<T>/Phonons`, qhaflow takes:

- the structure from `pw.in`;
- the force constants from `FORCE_CONSTANTS` (Ry/bohr², converted to eV/Å²). If that file is missing, they are rebuilt from `phonopy_disp.yaml` (in bohr) and the forces in `supercell-*/<prefix>-forces.out` or `pw.out` (Ry/bohr).

Adoption writes `phonon_check.json` with the source used and the check of the Γ frequencies: look at it before launching the ensemble.

**Chemical species.** In external files, species are matched to `ATOMIC_SPECIES` of `00_input/pw.in` by label, or by chemical symbol if the label is not there. Masses always come from `00_input/pw.in`.

`--from` is needed only once: later runs, including the drivers, proceed normally. Try it with `--dry-run` first.

**Mind the physics.** Reusing a QHA done with another code or other pseudopotentials (e.g. GPAW) and then computing phonons and ensemble with QE mixes two setups. V(T) is not the equilibrium of the new setup. For final results, run the whole chain with the same setup.

## Redoing a stage

- `qhaflow prepare STAGE` regenerates the inputs of the unfinished tasks, for example after changing `qe.overrides`. Finished tasks are left untouched.
- `qhaflow collect STAGE` repeats the post-processing. It refuses if some tasks are not finished; with `--force` it proceeds anyway.
- `qhaflow reset STAGE` removes STAGE and all following stages from the state. Folders are kept, and on the next `run` finished tasks are recognised and reused. To really redo a calculation, delete its folder as well.

## Troubleshooting

| symptom | where to look |
|---|---|
| what is going on | `qhaflow status`, `.qhaflow/qhaflow.log` |
| failed task | `run.log` and `pw.out` in the task folder; `.qhaflow/logs/qha-<stage>-<job>_<index>.out` |
| the workflow does not advance | `.qhaflow/logs/qha-driver-<job>.out`: did the driver find its environment and the `qhaflow` command? |
| `sbatch failed: ...` | the message comes from SLURM; try `sbatch --test-only .qhaflow/scripts/<stage>_s1_c0.sh` |
| "invalid account or expired budget" | wrong account in the profile, or expired budget (on CINECA: `saldo -b`) |
| "jobs still in the queue" | normal: some jobs of the project are still queued and the driver will continue by itself |
| "another qhaflow process is running" | a `qhaflow run` is already active on this project (lock in `.qhaflow/lock`) |
| sscha generation error | `ensemble_k/sscha/sscha_generate.log` |
| unreadable observable | the file expected by the parser in `conf_NNNN/` (remember `qe.keep_in_outdir` if it lives in the `outdir`); command output in `run.log` |

A submission rejected by `sbatch` does not consume attempts: once the problem is fixed, just run `qhaflow run` again.
