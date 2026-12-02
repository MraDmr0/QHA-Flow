# Code structure and extensions

## Modules

```
src/qhaflow/
├── cli.py            `qhaflow ...` commands
├── config.py         qhaflow.yaml schema (dataclasses) and validation
├── engine.py         stage progression, submission, retries, --from
├── stages.py         the seven stages: prepare / task_done / retry / collect / adopt / requires
├── state.py          .qhaflow/state.json with locking
├── slurm.py          sbatch scripts (arrays and driver), sbatch / squeue / scancel
├── backends.py       QE and ASE backends: writing tasks, reading energy/forces/structures
├── mlip.py           standalone: make_calculator() and the MLIP worker (numpy + ASE only)
├── qe/pwinput.py     reading and writing pw.x inputs
├── qe/pwoutput.py    reading pw.x outputs (convergence, energy, forces, geometry)
├── structures.py     ASE <-> phonopy, JSON storage of structures
├── phonons.py        displacements, force constants, checks, thermal properties, adoption
├── qha.py            phonopy QHA and grid checks
├── dynmat.py         Γ modes of the supercell, QE-format dynmat for sscha
├── ensemble.py       harmonic sampling (native) and sscha call
├── observables.py    observable parsers, averages, convergence plots
├── constants.py      physical constants (QE 7.x / CODATA 2018)
└── data/
    ├── config_template.yaml
    └── sscha_generate.py      standalone script for the sscha environment
```

The physics (`phonons`, `qha`, `ensemble`, `dynmat`, `observables`) knows nothing about SLURM, and the orchestration (`engine`, `slurm`, `state`) knows nothing about physics. The stages connect the two.

## Stage interface

```python
class Stage:
    name: str                    # name used in CLI, config and state
    calculation: str | None      # "scf", "relax", "vc-relax" or None (no tasks)
    needs_marker: bool           # a task is finished only with .qhaflow_done

    def prepare(self, ctx) -> list[Path]          # creates inputs, returns the task folders
    def task_done(self, d) -> bool                # is the task in d finished?
    def retry(self, ctx, d) -> None               # prepares d for a new attempt
    def collect(self, ctx) -> dict                # {"errors": [...], "warnings": [...], "info": "..."}
    def adopt(self, ctx) -> list[str]             # for --from: adopt results already on disk
    def requires(self, ctx) -> list[Path]         # files needed to start from this stage
```

`ctx` (`stages.Context`) holds the config, the project folder and the parsed pw.x template, plus a few helpers: `volume_dirs()`, `state_points()`, `legacy_temp_dir()`.

## Common extensions

**A new observable.** Often the package need not change: `observable.commands` computes it and `parser: "python:my_module:read"` reads it, with

```python
# my_module.py, importable from qhaflow's environment
import numpy as np
def read(folder):
    return np.loadtxt(folder / "result.dat")
```

For a parser shipped with the package, add a case to `observables.get_parser`.

**Another code.** Any code with an ASE calculator already works through the `ase` backend ([08_mlip.md](08_mlip.md)). A code run as an external program needs a class in `backends.py` like `QEBackend`, which must:

- write the input of a calculation given structure and calculation type (`write_input`);
- recognise a finished calculation (`is_converged`, `has_output`);
- read energy, forces (eV/Å) and final geometry (`read_energy`, `read_forces`, `read_final_structure`);
- prepare a retry (`backup`).

`backends.for_dir` tells which backend produced a folder from its content.

**A scheduler other than SLURM.** Replace `slurm.array_script`, `driver_script`, `submit`, `active_jobs` and `cancel`. The `local` executor in `engine.py` shows the minimal contract: run `bash run.sh` in each folder.

## Tests

```bash
pip install -e ".[test]"
pytest -q tests/
```

The tests need neither QE nor SLURM. `tests/mock_pw.py` is a fake `pw.x`: it reads `pw.in`, computes energies and forces with ASE's EMT (fcc Cu) and writes an output in pw.x format, in Ry and bohr, including blocks that could confuse the parser. Fake `sbatch` and `squeue` commands simulate the queue.

| test | what it checks |
|---|---|
| `test_local_pipeline` | full workflow (two pressures, two temperatures, two ensembles), with a simulated crash and its recovery |
| `test_slurm_pipeline` | full workflow through sbatch/squeue, with split arrays, `%N` and the chain of drivers |
| `test_ensemble_statistics` | sampler against phonopy's analytic thermal displacements |
| `test_parse_example_inputs` | reading the 511-atom NV input (only if the example is available) |
| `test_start_from_legacy_results` | `--from` with folders in the style of the old scripts |
| `test_start_from_missing_inputs` | `--from` refused when files are missing |
| `test_failed_sbatch_does_not_consume_retries` | an sbatch rejection consumes no attempts |
| `test_start_from_ensemble_with_legacy_temperature_folder` | adoption of an old `T_0.0` with `FORCE_CONSTANTS` |
| `test_adopt_legacy_forces_in_bohr` | force constants rebuilt from forces in Ry/bohr and `phonopy_disp.yaml` in bohr |
| `test_separate_environments` | sscha only in its environment, observable in its own, pw.x in neither; `evenodd` pairs recognised |
| `test_unknown_environment_is_rejected` | undefined environment name |
| `test_keep_files_in_outdir` | `scf.xml` and the observable's XML survive the cleanup, `scf.save/` does not |
| `test_keep_in_outdir_rejects_parent_paths` | patterns with `..` rejected |
| `test_group_samples_pairings` | detection of consecutive pairs, pairs as halves, no pairs |
| `test_bootstrap_d_e_errors` | bootstrap error on D vs linear error propagation; pairs vs single configurations |
| `test_tensor_observable_in_pipeline` | full workflow with a 3×3 observable, D/E and bootstrap errors |
| `test_mlip.py::test_make_calculator` | presets, `module:callable`, clear error when the model package is missing |
| `test_mlip.py::test_mlip_vc_relax_matches_direct_ase` | worker vc-relax = direct ASE `FrechetCellFilter` relax; labels kept; one model load |
| `test_mlip.py::test_mlip_full_pipeline_local` | full workflow with the MLIP backend; one model load per stage, not per task |
| `test_mlip.py::test_mlip_matches_qe_mock` | same physics through the MLIP backend and the mock pw.x: same V(T) and force constants |
| `test_mlip.py::test_mlip_relax_restart` | a relax cut by `max_steps` resumes from `relax.traj` |
| `test_mlip.py::test_mlip_slurm_blocks` | blocks of `tasks_per_job` per array element, GPU profile, model environment, one load per block |
| `test_failed_observable_does_not_redo_scf` | failed observable: only the observable is repeated, the SCF only if the outdir is missing |

The full suite takes about 10–15 minutes, because several tests run the whole workflow.

## Known limitations

- **Cell scaling.** Isotropic only: the QHA is at fixed cell shape.
- **Pressure in old files.** With `--from` and an old `volume-temperature.dat`, the pressure is assumed, not checked. Old `T_*` folders are only matched to state points with P = 0.
- **pyzfs parser.** It reads the `D_tensor` element of pyzfs' XML. Check it against your pyzfs version; alternatively use `loadtxt` or a `python:` parser.
- **sscha backend.** Tested only with a fake sscha package, which checks environment isolation and file flow, not the physics of sscha.
