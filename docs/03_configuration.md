# `qhaflow.yaml` reference

Every key is optional. The "default" column gives the value used when the key is missing. An unknown key, for example a typo, makes loading the config fail immediately with a message naming it.

## `project`

| key | default | description |
|---|---|---|
| `input` | `00_input/pw.in` | complete pw.x input, relative to the config folder |

## `environments`

Named shell snippets (conda activation, `module load`, environment variables), used when packages conflict with each other. They are referenced by name from `ensemble.sscha_environment`, `observable.environment` and `slurm.profiles.<name>.environment`. An undefined name is an error when the config is loaded.

```yaml
environments:
  phonopy: |
    source ~/miniconda3/bin/activate
    conda activate phonopy
  sscha: |
    source ~/miniconda3/bin/activate
    conda activate sscha
  pyzfs: |
    source ~/miniconda3/bin/activate
    conda activate pyzfs
```

Where each reference is used:

- **`slurm.profiles.<p>.environment`**: runs at the top of the sbatch script, before `setup`. For the `driver` profile it must be the environment where qhaflow is installed.
- **`ensemble.sscha_environment`**: sscha generation runs as a subprocess (`bash -c "<environment>; python sscha_generate.py ..."`) in the driver job or on the login node. The script does not import qhaflow, so sscha and cellconstructor need not coexist with phonopy.
- **`observable.environment`**: in `run.sh` the observable commands run in a `( ... )` subshell that activates the environment first. pw.x never sees it. Modules loaded by the `dft` profile, such as MPI, remain available unless the environment contains `module purge`.

## `calculators` and `stage_calculators`

Which code computes each stage: Quantum ESPRESSO (the `qe` section below, always available as calculator `qe`) or an ASE calculator such as a machine-learned potential. See [08_mlip.md](08_mlip.md) for every key.

```yaml
calculators:
  pet: {type: ase, model: upet, kwargs: {model: pet-omat-l, device: cuda},
        environment: upet, profile: gpu}
stage_calculators:
  default: pet
  ensemble: qe
```

## `qe`

| key | default | description |
|---|---|---|
| `command` | `srun pw.x -in pw.in > pw.out` | command run in each task folder; must read `pw.in` and write `pw.out` |
| `outdir` | `./tmp` | pw.x `outdir`; if relative, it lives inside the task folder |
| `cleanup_outdir` | `true` | deletes the `outdir` after a successful task; only for relative paths without `..` |
| `keep_in_outdir` | `[]` | glob patterns, relative to `outdir`, of files that survive the cleanup |
| `overrides` | `{}` | namelist changes, for every stage (`all`) or for a specific stage |
| `kpoints` | `{}` | `K_POINTS` per stage, e.g. `gamma` or `"automatic 2 2 2 0 0 0"` |

**Files to keep.** `keep_in_outdir` is for small files that must be kept next to large ones that should go. A typical case is QE's `scf.xml` and the XML written by pyzfs, next to `scf.save/` with the wavefunctions:

```yaml
qe:
  outdir: ./tmp
  keep_in_outdir: ["*.xml"]
```

After a successful task the `outdir` contains only `tmp/scf.xml` and `tmp/zfs.xml`; `scf.save/` is deleted. The rules are:

- `*.xml` only looks at the first level of the `outdir`; `**/*.xml` also descends into subfolders (and would therefore also keep `scf.save/data-file-schema.xml`);
- paths do not change: the observable parser reads, for example, `pyzfs:tmp/zfs.xml`;
- absolute patterns or patterns containing `..` are rejected when the config is loaded;
- the option applies to every task (relax, phonons, ensemble). If `observable.keep_outdir` is `true`, the ensemble `outdir` is kept entirely.

Example of `overrides`:

```yaml
qe:
  overrides:
    all:
      control: {verbosity: low}
      electrons: {conv_thr: 1.0d-10}
    vc_relax:
      cell: {press_conv_thr: 0.1}
    volumes_relax:
      control: {forc_conv_thr: 1.0d-5}
      system: {degauss: null}          # null removes the key
  kpoints:
    ensemble: "automatic 2 2 2 0 0 0"
```

Stage keys are added to those of `all` and take precedence.

How values are written in Fortran:

- YAML booleans → `.true.`/`.false.`;
- numbers → as they are;
- strings that already look like Fortran literals (`1.0d-5`, `.true.`, `'bfgs'`) → unchanged;
- other strings → quoted.

Some keys are managed by qhaflow and are overwritten:

- `calculation`, `tprnfor = .true.`, `tstress = .true.` (scf and vc-relax), `outdir`;
- `ibrav = 0`, `nat`, `ntyp`.

The cell is always written as `CELL_PARAMETERS angstrom` and positions as `ATOMIC_POSITIONS angstrom`; `celldm`, `A`, `B`, ... are removed. `&IONS` is written only for relax calculations and `&CELL` only for vc-relax. Other cards (`HUBBARD`, `OCCUPATIONS`, ...) are copied verbatim. Integer keys written as floats (e.g. `nspin = 2.0`) are fixed, since pw.x would fail to read them.

## `vc_relax`

| key | default | description |
|---|---|---|
| `enabled` | `true` | `false`: the input structure is already the equilibrium one (V_DFT) and the vc-relax is skipped |

## `volumes`

The volume grid, as factors V/V_DFT. It can be given in two ways:

| key | default | description |
|---|---|---|
| `scales` | — | explicit list, e.g. `[0.96, 0.98, 1.00, 1.02, 1.04]`; takes precedence when present |
| `min`, `max`, `step` | `0.95`, `1.09`, `0.01` | regular grid, end points included |

The grid must be converged. The `qha` stage checks by itself that V(T) stays away from its edges.

## `phonons`

| key | default | description |
|---|---|---|
| `supercell_matrix` | `[1, 1, 1]` | phonon supercell: diagonal (3 integers) or 3×3 matrix; `[1,1,1]` if the input is already a supercell |
| `displacement` | `0.0106` | displacement amplitude, in Å (0.02 bohr) |
| `symprec` | `1e-5` | phonopy symmetry tolerance |
| `symmetrize_fc` | `true` | symmetrise the force constants (acoustic sum rule) |
| `mesh` | `[1, 1, 1]` | q-point mesh for the thermal properties |
| `t_min`, `t_max`, `t_step` | `0`, `2000`, `62.5` | temperatures (K) of the thermal properties |
| `cutoff_frequency` | `1.0` | THz; modes below this frequency are excluded from F_vib |
| `acoustic_tolerance` | `0.5` | THz; warning if the 3 acoustic modes at Γ exceed it |
| `imaginary_tolerance` | `0.1` | THz; a frequency below `-tolerance` counts as imaginary |
| `fail_on_imaginary` | `true` | imaginary modes are an error (with `false`, only a warning) |

## `qha`

| key | default | description |
|---|---|---|
| `eos` | `birch_murnaghan` | equation of state: `vinet`, `birch_murnaghan` or `murnaghan` |
| `t_max` | `1000` | maximum QHA temperature (K) |
| `pressures` | `[0.0]` | pressures (GPa); a separate QHA is run for each |
| `edge_margin` | `0.1` | fraction of the grid width: V(T) must stay at least this far from the edges |
| `thin_number` | `3` | plot one curve every this many temperatures |

## `temperatures`

| key | default | description |
|---|---|---|
| `values` | `[0.0]` | temperatures (K) of the state points |

The state points are all combinations of `temperatures.values` and `qha.pressures`.

## `ensemble`

| key | default | description |
|---|---|---|
| `backend` | `native` | `native` (numpy, see [06_physics_and_units.md](06_physics_and_units.md)) or `sscha` |
| `n_configs` | `100` | configurations per ensemble; must be even if `antithetic` |
| `n_ensembles` | `1` | independent ensembles per state point |
| `antithetic` | `true` | configurations in +u/−u pairs (with `sscha`, passed as `evenodd` to `Ensemble.generate`) |
| `classical` | `false` | classical instead of quantum distribution; `native` only |
| `seed` | `1234` | random seed (`null` = not reproducible); `native` only |
| `imaginary` | `error` | imaginary modes: `error`, or `abs` to use \|ω\|; `native` only |
| `n_translations` | `3` | zero-frequency modes excluded from the sampling |
| `sscha_environment` | `null` | environment with python-sscha and cellconstructor (`sscha` backend only) |

## `observable`

| key | default | description |
|---|---|---|
| `name` | `energy` | name, used in the result files |
| `commands` | `[]` | shell commands run in each configuration after pw.x |
| `environment` | `null` | environment activated before the commands |
| `parser` | `energy` | how to read the value (see below) |
| `keep_outdir` | `false` | keep the whole configuration `outdir` after success |
| `tensor_3x3` | `false` | the value is a 3×3 tensor: also compute D and E of the mean tensor |
| `n_bootstrap` | `1000` | bootstrap resamples for the errors on D and E (0 = no bootstrap) |
| `bootstrap_seed` | `0` | seed of the bootstrap (`null` = not reproducible) |

Available parsers:

| `parser` | value read |
|---|---|
| `energy` | total energy from `pw.out` (eV) |
| `pyzfs` or `pyzfs:path` | D tensor (3×3) from pyzfs' XML output (default path: `zfs.xml`) |
| `loadtxt:file` | `numpy.loadtxt` of a file written by the commands |
| `python:module:function` | `function(folder: Path) -> array`, your own function importable from Python |

Example with pyzfs:

```yaml
qe:
  keep_in_outdir: ["*.xml"]
observable:
  name: zfs
  environment: pyzfs
  commands:
    - "mpirun -np 1 pyzfs --wfcfmt qeh5 --path ./tmp/scf.save > zfs.out"
  parser: "pyzfs:tmp/zfs.xml"
  tensor_3x3: true
```

The pyzfs command and its flags depend on the pyzfs version and on how QE was compiled (`qeh5` needs HDF5 wavefunctions). Check them on one configuration before running the whole ensemble. If pyzfs writes its XML inside the `outdir`, keep it with `qe.keep_in_outdir`, otherwise it is deleted together with the wavefunctions.

## `slurm`

| key | default | description |
|---|---|---|
| `executor` | `slurm` | `slurm`, or `local` for sequential execution in the current process |
| `max_array_size` | `1000` | maximum tasks per array; must be below the cluster's `MaxArraySize` (`scontrol show config`) |
| `max_concurrent` | `0` | simultaneous tasks per array (`%N`); 0 = no limit |
| `max_retries` | `2` | extra attempts per task; a task can therefore be submitted `max_retries + 1` times |
| `driver_command` | `qhaflow` | command used by the driver to call qhaflow |
| `profiles` | `dft`, `driver` | resource profiles (see below) |
| `stage_profiles` | `{}` | profile per stage, e.g. `{volumes_relax: dft_long}`; the default is the stage calculator's `profile`, then `dft` |

Each profile has three fields:

| field | description |
|---|---|
| `directives` | become `#SBATCH --key=value` lines; `true` becomes `#SBATCH --key` |
| `environment` | name of an environment, run first |
| `setup` | shell lines run before the work (modules, variables) |

The `driver` profile is mandatory with the `slurm` executor. The `dft` profile is the default for every stage with tasks.

```yaml
slurm:
  profiles:
    dft:
      directives: {account: my_account, partition: boost_usr_prod, nodes: 1,
                   ntasks-per-node: 4, cpus-per-task: 8, gres: "gpu:4", time: "05:00:00"}
      setup: |
        module purge
        module load quantum-espresso
        export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
    dft_long:
      directives: {account: my_account, partition: boost_usr_prod, time: "24:00:00"}
      setup: |
        module load quantum-espresso
    driver:
      environment: phonopy
      directives: {account: my_account, partition: lrd_all_serial, ntasks: 1, time: "02:00:00"}
      setup: |
        module purge
  stage_profiles:
    volumes_relax: dft_long
```
