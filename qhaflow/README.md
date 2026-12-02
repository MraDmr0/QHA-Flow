# qhaflow

**Quasi-harmonic approximation and harmonic vibrational averaging with phonopy and Quantum ESPRESSO, driven through SLURM job arrays.**

qhaflow takes a Quantum ESPRESSO input and runs, unattended, the whole chain:

```
vc-relax ─▶ volume grid (relax) ─▶ phonons at each volume ─▶ QHA: V(T, P)
        ─▶ relax at V(T, P) ─▶ phonons at V(T, P) ─▶ harmonic ensemble at T
        ─▶ SCF + observable on every configuration ─▶ average ± error
```

It was written to compute temperature-dependent properties of point defects (e.g. the zero-field splitting of the NV⁻ center in diamond, including zero-point effects), but any observable that can be evaluated on a single configuration works.

## Features

- **One command, no babysitting.** `qhaflow run` submits each stage as SLURM job arrays plus a light *driver* job (`afterany`) that collects results and moves on. No process sits waiting for the queue.
- **Robust to failures.** Failed tasks are resubmitted automatically. Interrupted relaxations restart from their last geometry. A failed observable does not redo a converged SCF. A rejected `sbatch` consumes no retries.
- **Automatic quality checks.** The workflow stops on imaginary modes, on acoustic modes that are not ~0 at Γ, on an E(V) minimum at the edge of the grid, and when V(T) gets too close to the edges of the volume grid.
- **Quantum or classical harmonic sampling.**
  - A native numpy sampler with antithetic (±u) pairs. It is validated against phonopy's thermal displacements.
  - An optional python-sscha backend (antithetic pairs via `evenodd`).
  - Pairs are detected from the displacements; standard errors are computed on pair means, and bootstrap errors are given for D and E of a 3×3 tensor.
- **Clean pw.x I/O.**
  - Namelist values are kept verbatim.
  - Species labels, isotopic masses and `if_pos` survive into supercells.
  - Integer keys written as floats (`nspin = 2.0`) are fixed.
  - Per-stage namelist and k-point overrides.
- **Separate environments.** phonopy, sscha/cellconstructor and the observable code (e.g. pyzfs) can each live in their own conda environment.
- **Restart from anywhere.** `--from STAGE` adopts results already on disk, including outputs of plain QE runs and of earlier script-based workflows.
- **Selective cleanup.** Wavefunctions are deleted after each task, while chosen files (e.g. `*.xml`) are kept.
- **Machine-learned potentials.** Any stage can use an ASE calculator (PET-MAD/PET-OMat via upet, MACE, SevenNet, ORB, or your own factory) in its own Python environment. One worker loads the model once per job and computes a whole block of tasks; vc-relax uses the model stress. A typical setup: MLIP for structures and phonons, DFT only for the ensemble observable.

## Installation

```bash
git clone <repository-url> qhaflow
cd qhaflow
pip install -e .              # numpy, ase, phonopy, pyyaml, matplotlib
pip install -e ".[sscha]"     # optional: python-sscha backend
pip install -e ".[test]"      # optional: test suite
```

Python ≥ 3.9 is required. `pw.x` must be available on the compute nodes, where Python is not needed.

## Quick start

```bash
mkdir my_run && cd my_run
qhaflow init                      # writes qhaflow.yaml and 00_input/
cp /path/to/pw.in 00_input/       # complete pw.x input (parameters + structure)
$EDITOR qhaflow.yaml              # pw.x command, SLURM profiles, grid, temperatures, observable
qhaflow run --dry-run             # writes inputs and sbatch scripts, submits nothing
qhaflow run                       # go
qhaflow status
```

A minimal configuration:

```yaml
qe:
  command: "srun pw.x -nk 1 -in pw.in > pw.out"
  keep_in_outdir: ["*.xml"]
volumes:   {min: 0.95, max: 1.09, step: 0.01}
phonons:   {supercell_matrix: [1, 1, 1], mesh: [1, 1, 1]}
qha:       {pressures: [0.0]}
temperatures: {values: [0.0, 300.0]}
ensemble:  {n_configs: 200}
observable:
  name: zfs
  commands: ["mpirun -np 1 pyzfs --wfcfmt qeh5 --path ./tmp/scf.save > zfs.out"]
  parser: "pyzfs:tmp/zfs.xml"
  tensor_3x3: true
slurm:
  profiles:
    dft:
      directives: {account: my_account, partition: my_partition, nodes: 1, time: "04:00:00"}
      setup: "module load quantum-espresso"
    driver:
      directives: {account: my_account, partition: my_serial_partition, ntasks: 1, time: "01:00:00"}
      setup: "source ~/miniconda3/bin/activate && conda activate phonopy"
```

Results end up in `03_temperatures/observable_<name>_summary.json`: mean and standard error for each (T, P), plus D and E with bootstrap errors for a 3×3 tensor.

## Project layout

```
my_run/
├── 00_input/pw.in
├── 01_relax/                              vc-relax → V_DFT
├── 02_volumes/vol_X/{Relax,Phonons}       E(V), F_vib(V, T)
├── 02_volumes/qha_P<P>GPa/                phonopy-qha outputs and plots
├── 03_temperatures/T_<T>_P_<P>/           relax, phonons, ensemble at V(T, P)
└── .qhaflow/                              state, logs, generated scripts
```

## Commands

| command | effect |
|---|---|
| `qhaflow init` | write a template configuration |
| `qhaflow run [--until S] [--from S] [--dry-run] [--retry-failed]` | advance the workflow |
| `qhaflow status` | progress of every stage |
| `qhaflow prepare S` / `collect S` / `reset S` | regenerate inputs / redo post-processing / forget a stage |
| `qhaflow stages` | list the stages |

## Documentation

Full documentation is in [`docs/`](docs/README.md):

| | |
|---|---|
| [Getting started](docs/01_getting_started.md) | installation, first project, commands |
| [Concepts](docs/02_concepts.md) | stages, tasks, driver jobs, workflow state |
| [Configuration](docs/03_configuration.md) | every key of `qhaflow.yaml` |
| [Stages](docs/04_stages.md) | inputs, outputs and checks of each stage |
| [Restarts and errors](docs/05_restarts_and_errors.md) | retries, `--from`, troubleshooting |
| [Physics and units](docs/06_physics_and_units.md) | QHA, sampling, averages, units |
| [Development](docs/07_development.md) | code structure, extensions, tests |
| [MLIP](docs/08_mlip.md) | machine-learned potentials instead of QE |

`examples/nv_diamond/` contains a complete configuration for the NV⁻ center in a 511-atom diamond supercell on the Leonardo cluster.

## Tests

```bash
pytest -q tests/
```

The tests need neither Quantum ESPRESSO nor SLURM: a mock `pw.x` (ASE EMT, fcc Cu) and fake `sbatch`/`squeue` commands run the complete workflow end to end, including crash recovery, restarts from earlier results and environment isolation. The full suite takes about 10–15 minutes.

## Known limitations

- Isotropic volume scaling only (fixed cell shape).
- The pyzfs parser reads the `D_tensor` element of pyzfs' XML; check it against your pyzfs version.
- The sscha backend is tested with a stub package only.

See [Known limitations](docs/07_development.md#known-limitations) for details.

## Requirements and credits

qhaflow builds on [phonopy](https://phonopy.github.io/phonopy/), [ASE](https://wiki.fysik.dtu.dk/ase/) and [Quantum ESPRESSO](https://www.quantum-espresso.org/), and optionally [python-sscha](https://sscha.eu/) and [pyzfs](https://github.com/hema-ted/pyzfs). Please cite them when you use qhaflow.
