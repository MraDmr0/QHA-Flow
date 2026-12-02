# Machine-learned potentials (MLIP)

Any stage can be computed with an ASE calculator instead of Quantum ESPRESSO: typically a universal or fine-tuned machine-learned interatomic potential (PET-MAD / PET-OMat, MACE, SevenNet, ORB, ...). The rest of the workflow (phonopy, QHA, sampling, averages, retries, `--from`) is unchanged.

## Why a dedicated backend

You could already replace `qe.command` with a script that evaluates energies and forces with an MLIP, but every task would load the model again, and for an MLIP the initialisation (imports, weights, GPU setup, compilation) usually costs far more than the evaluation itself. With the ASE backend:

- one **worker** process loads the model **once** and computes a whole block of tasks (all phonon displacements of a stage, for example);
- relaxations are done with ASE optimisers, and the vc-relax uses `FrechetCellFilter` with the model stress, so no volume interpolation is needed;
- the model runs in **its own Python environment**: the worker imports only numpy and ASE plus the model package, never phonopy or the rest of qhaflow.

## Configuration

```yaml
environments:
  phonopy: |                        # qhaflow itself (driver jobs)
    source ~/miniconda3/bin/activate
    conda activate phonopy
  upet: |                           # the model: ase + upet (+ torch, CUDA, ...)
    source ~/miniconda3/bin/activate
    conda activate upet

calculators:
  pet:
    type: ase
    model: upet                     # preset, or "package.module:callable"
    kwargs: {model: pet-omat-l, device: cuda}
    environment: upet
    profile: gpu                    # SLURM profile of its jobs
    tasks_per_job: 0                # 0 = all tasks of a stage in one job (one model load)
    inline: false                   # true = run inside the driver job, no sbatch
    relax:
      fmax: 1.0e-3                  # eV/A
      max_steps: 2000
      optimizer: BFGS               # any ase.optimize class
      pressure_GPa: 0.0             # target pressure of the vc-relax

stage_calculators:
  default: pet                      # every stage with the MLIP...
  ensemble: qe                      # ...except the ensemble, e.g. for an observable that needs DFT

slurm:
  profiles:
    gpu:
      directives: {account: my_account, partition: boost_usr_prod, gres: "gpu:1",
                   ntasks: 1, cpus-per-task: 8, time: "01:00:00"}
      setup: |
        module purge
```

| key | default | description |
|---|---|---|
| `type` | `qe` | `qe` (pw.x, the `qe` section) or `ase` |
| `model` | — | preset name or `"package.module:callable"` returning an ASE calculator |
| `kwargs` | `{}` | arguments of that callable (model name, version, device, dtype, path, ...) |
| `environment` | `null` | environment with the model; without it, the Python running qhaflow is used |
| `profile` | `dft` | SLURM profile of its jobs (`slurm.stage_profiles` still takes precedence) |
| `tasks_per_job` | `0` | tasks per array element; 0 = all the tasks of the stage in one element |
| `inline` | `false` | run the worker in the qhaflow process (driver job or login node) |
| `relax.*` | see above | ASE relaxation settings (QE uses its own `forc_conv_thr`, ...) |

The calculator `qe` always exists. `stage_calculators` maps stage names (or `default`) to calculator names; stages not listed use `default`, and without `default` they use `qe`. `tasks_per_job` also works for QE, by defining a `calculators.qe` entry with `type: qe`: several small SCFs then run one after the other in the same job.

### Presets

The following interfaces are implemented, however only upet has been tested.

| preset | calculator |
|---|---|
| `upet` | `UPETCalculator` from `upet.calculator` or `upet.ase` (whichever the installed version has): PET-MAD, PET-OMat, PET-OAM, ... |
| `pet-mad` | `pet_mad.calculator.PETMADCalculator` (older package) |
| `mace-mp`, `mace-off`, `mace` | `mace.calculators.mace_mp`, `mace_off`, `MACECalculator` |
| `sevennet` | `sevenn.calculator.SevenNetCalculator` |
| `orb` | `orb_models.forcefield.calculator.ORBCalculator` |
| `emt` | `ase.calculators.emt.EMT` (for tests) |

Anything else: `model: "my_package.my_module:build"`, where `build(**kwargs)` returns an ASE calculator. This is also the way to set charge, spin or any model-specific option.

Model names and versions belong to the model package: for upet, `from upet import list_upet; list_upet()` lists them. The vc-relax needs a model that returns the stress.

**Compute nodes without internet** (e.g. Leonardo): a model that downloads its weights on first use fails there. Download the checkpoint once on the login node and pass its path, e.g. for upet:

```yaml
calculators:
  omat:
    type: ase
    model: upet
    kwargs: {model: pet-omat-l, checkpoint_path: /path/to/pet-omat-l-v1.0.0.ckpt, device: cuda}
    environment: upet
  les:                              # same calculator class, your own fine-tuned weights
    type: ase
    model: upet
    kwargs: {model: pet-omat-l, checkpoint_path: /path/to/model_LES_huber-pet.ckpt, device: cuda}
    environment: upet
```

Several calculators can be defined and assigned to different stages, or swapped by changing `stage_calculators` (after `qhaflow reset` of the stages to recompute).

## Using the calculator outside qhaflow

The same factory is available as a plain function:

```python
from qhaflow.mlip import make_calculator

calc = make_calculator("upet", model="pet-omat-l", device="cuda")
calc = make_calculator("mace-mp", model="medium", default_dtype="float64")
calc = make_calculator("my_package.my_module:build", path="nv.model")
atoms.calc = calc
```

`qhaflow/mlip.py` imports only numpy and ASE at module level. To use it in the model environment without pulling phonopy in, install qhaflow there without dependencies:

```bash
conda activate upet
pip install --no-deps -e /path/to/qhaflow
```

This is optional: in jobs, qhaflow copies the worker into `.qhaflow/mlip/qhaflow_mlip.py` and runs that file with the model environment's `python`.

## How tasks run

A task folder of an ASE stage contains:

| file | content |
|---|---|
| `task.json` | calculation (`scf`, `relax`, `vc-relax`), fmax, max_steps, optimizer, pressure |
| `input.extxyz` | starting structure; array `qe_ifpos` holds the fixed coordinates |
| `relax.traj`, `relax.log` | trajectory and optimiser log of a relax |
| `result.extxyz` | final structure with energy (eV), forces (eV/Å) and stress |
| `result.json` | converged, energy, max force, steps, volume, pressure, timing |
| `error.log` | traceback, if the task raised an exception |
| `.qhaflow_done` | written only if the task converged |

The worker (`python qhaflow_mlip.py --spec spec.json --manifest ... --start i --count k`) loads the model once, skips the folders already done, computes the others one after the other, and records failures per task without stopping the block. The model specification is in `.qhaflow/mlip/spec_<calculator>.json`; the worker output goes to the SLURM log of the array (or `.qhaflow/logs/mlip-<stage>.log` for local or inline runs).

With the `slurm` executor, each array element runs one worker on `tasks_per_job` tasks, and `max_array_size` limits the elements per array. With `inline: true` or the `local` executor, the worker runs at once, in the environment of the calculator, as a subprocess of qhaflow.

**Retries.** A task without a converged result is retried like any other. A relax that hit `max_steps` resumes from the last frame of `relax.traj`, so increasing `max_retries` is enough to let a long relaxation finish across several jobs.

**Switching backend.** The backend that wrote a folder is recognised from its content (`task.json` means ASE). To recompute a stage with another calculator, change `stage_calculators`, run `qhaflow reset STAGE` and delete the stage folders you want recomputed.

## Ensemble and observables

With an ASE calculator in the `ensemble` stage, there is no pw.x and therefore no `observable.commands`. Use `parser: energy`, or `parser: "python:module:function"` reading `result.extxyz` in each configuration folder. For an observable that needs DFT (the ZFS from pyzfs, for instance), keep `ensemble: qe` and use the MLIP for everything else.

## Things to check

- **Charge and spin.** Universal models know neither: a charged defect or a triplet state (e.g. NV⁻) needs a model trained or fine-tuned on DFT data of that system and setup.
- **Phonons and QHA are demanding.** They depend on second derivatives and on small free-energy differences between volumes. Compare the Γ frequencies of the model with DFT at one volume before trusting the QHA.
- **Mixed setups.** If structures and phonons come from the MLIP and the ensemble from DFT, the equilibrium geometry is the model's, not the DFT minimum. A DFT SCF at the equilibrium structure with small residual forces is a quick consistency check.
- **Precision.** For phonons, run the model in double precision when it offers the option (e.g. `default_dtype: float64` in MACE); finite displacements of 0.01 Å are sensitive to numerical noise in the forces.
