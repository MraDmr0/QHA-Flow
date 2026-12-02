# Stages in detail

For each stage: what it prepares, what its collect produces and which checks it runs. **Errors** stop the workflow (state `failed`). **Warnings** are only written to the log.

## 1. `vc_relax`

**Prepares** `01_relax/pw.in` (`calculation = 'vc-relax'`) from the structure in `00_input/pw.in`. With `vc_relax.enabled: false` no calculation is run: the input structure is taken as it is.

**Produces** in `01_relax/`:

- `relaxed.json`: final structure, read from the "Begin/End final coordinates" block of `pw.out`;
- `relaxed.xyz`;
- V_DFT, written to the log.

`start.json` holds the starting structure and is used for restarts.

## 2. `volumes_relax`

**Prepares** a folder `02_volumes/vol_X/Relax` for every factor X of the grid. The relaxed cell is rescaled isotropically to V = X·V_DFT, keeping fractional coordinates fixed, and the internal coordinates are relaxed (`calculation = 'relax'`).

**Produces**:

- `relaxed.json` and `relaxed.xyz` in every `Relax` folder;
- `02_volumes/eos_vol.dat`: two columns, volume (Å³) and DFT energy (eV), of the relaxed structures.

**Warning** if the minimum of E(V) lies at the edge of the grid: the QHA will almost certainly fail.

## 3. `volumes_phonons`

**Prepares** in each `vol_X/Phonons`:

- with phonopy, the symmetry-distinct displacements (`displacement`, `supercell_matrix`, `symprec`);
- one `disp-NNN` folder per displaced supercell, with an SCF;
- `phonopy_disp.yaml` and `unitcell.json`.

**Produces**, again in `vol_X/Phonons`:

| file | content |
|---|---|
| `phonopy_params.yaml` | displacements and forces; opens with `phonopy.load()` |
| `force_constants.npy` | full supercell force constants, eV/Å², shape (N, N, 3, 3) |
| `FORCE_SETS`, `FORCE_CONSTANTS` | standard phonopy formats |
| `gamma_frequencies.dat` | frequencies at Γ of the supercell (THz and cm⁻¹) |
| `thermal_properties.yaml` | F_vib, S, C_v on `mesh`, from `t_min` to `t_max` |
| `phonon_check.json` | summary of the checks |

**Checks on the Γ frequencies of the supercell**:

- *error* for imaginary modes below `-imaginary_tolerance`, apart from the three acoustic ones (only a *warning* with `fail_on_imaginary: false`);
- *warning* if the three acoustic modes are not within `±acoustic_tolerance`.

phonopy is used with `primitive_matrix = 'P'`, so thermal properties refer to the input cell and are consistent with E(V) of the same cell.

## 4. `qha`

No DFT. **Reads** `eos_vol.dat` and the `thermal_properties.yaml` files, and runs phonopy's QHA for every pressure in `qha.pressures`.

**Writes** in `02_volumes/qha_P<P>GPa/` the same outputs as `phonopy-qha`:

- `helmholtz-volume.dat`, `volume-temperature.dat`, `thermal_expansion.dat`, `gibbs-temperature.dat`, `bulk_modulus-temperature.dat`, `Cp-temperature*.dat`, `gruneisen-temperature.dat`, ...;
- the corresponding pdf plots;
- `qha_summary.json`.

It also writes `02_volumes/state_points.json`: name, T, P and V of every requested state point, with V interpolated from V(T).

**Checks**:

- *error* if the minimum of E_DFT(V) lies at the edge of the grid;
- *error* if, for a requested temperature, V(T) falls within `edge_margin` of the grid edge, or T exceeds the maximum QHA temperature;
- *warning* if V(T) approaches the edge at other temperatures (with the T range involved).

`qha_summary.json` also reports `max_safe_temperature`. These checks replace the visual inspection of `helmholtz-volume.pdf`, which is still worth a look.

## 5. `temperatures_relax`

**Prepares** `03_temperatures/T_<T>_P_<P>/Relax` for every state point. It starts from the relaxed structure of the grid volume closest to V(T, P), rescales it isotropically to V(T, P) and relaxes its internal coordinates.

**Produces** `relaxed.json` and `relaxed.xyz`.

## 6. `temperatures_phonons`

Same as `volumes_phonons`, in the `T_<T>_P_<P>/Phonons` folders. With the `sscha` backend it also writes `dynmat_gamma_from_phonopy.dat`, the dynamical matrix at Γ in QE format, in the units cellconstructor expects (bohr, Ry/bohr², Ry mass units).

## 7. `ensemble`

**Prepares**, for every state point and every ensemble k (`T_.../Ensemble/ensemble_k/`):

- the displacements `displacements.npy` (n_configs × N × 3, Å). If the file already exists it is read back, so configurations do not change between runs;
- `ensemble_info.json`: frequencies, parameters, analytic and sampled mean square displacement per atom;
- one `conf_NNNN` folder per configuration, with an SCF followed by the observable commands.

**Produces**:

- in each `ensemble_k/`:
  - `observable_<name>.npy`: values per configuration;
  - `observable_<name>.json`: mean and standard error;
  - `convergence_<name>.pdf`: running mean versus number of configurations;
- `03_temperatures/observable_<name>_summary.json`: for every state point, the results of each ensemble and of all of them together (`all`). With `tensor_3x3: true` it also holds D, E, principal values and z axis of the mean tensor, with bootstrap errors `D_err` and `E_err`. Every result reports `pairing`, i.e. how the +u/−u pairs were detected.

The collect re-reads every value from all configurations each time. To recompute the averages, for example with another parser, just run `qhaflow collect ensemble`.

**Error** if the observable cannot be read in some configuration: the list of configurations and the cause are in the log.
