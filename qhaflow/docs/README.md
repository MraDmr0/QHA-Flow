# qhaflow documentation

qhaflow automates two procedures with phonopy and Quantum ESPRESSO on a SLURM cluster:

- the **quasi-harmonic approximation (QHA)** of the equilibrium volume V(T, P);
- the **harmonic vibrational average** of an observable (for example the zero-field splitting tensor) over configurations distributed according to the harmonic density matrix at temperature T.

It packages the procedure of the original example (`QHA_Example`, written for GPAW), keeps the same folder layout, and adds automatic submission, recovery of failed calculations and quality checks.

## Contents

| file | topic |
|---|---|
| [01_getting_started.md](01_getting_started.md) | installation, first project, essential commands |
| [02_concepts.md](02_concepts.md) | stages, folders, tasks, driver jobs, workflow state, commands |
| [03_configuration.md](03_configuration.md) | complete reference of `qhaflow.yaml` |
| [04_stages.md](04_stages.md) | what each stage does: inputs, outputs, checks |
| [05_restarts_and_errors.md](05_restarts_and_errors.md) | `--from`, retries, failed stages, troubleshooting |
| [06_physics_and_units.md](06_physics_and_units.md) | QHA, ensemble sampling, averages and errors, units |
| [07_development.md](07_development.md) | code structure, extensions, tests |
| [08_mlip.md](08_mlip.md) | machine-learned potentials (PET-MAD/PET-OMat, MACE, ...) instead of QE |

To get going, read [01_getting_started.md](01_getting_started.md) and start from `examples/nv_diamond/qhaflow.yaml`.
