# Physics and units

## Units

Internally qhaflow uses phonopy's default units: Å, eV, amu, THz. QE outputs are converted on reading with the QE 7.x constants (CODATA 2018):

| quantity | QE | qhaflow |
|---|---|---|
| energy | Ry | eV (× 13.605693122994) |
| forces | Ry/bohr | eV/Å |
| force constants | Ry/bohr² | eV/Å² |
| lengths | bohr / alat | Å (1 bohr = 0.529177210903 Å) |

The displacement amplitude `phonons.displacement` is in Å: the default 0.0106 Å corresponds to the 0.02 bohr of the original example. phonopy's thermal properties are in kJ/mol (F) and J/K/mol (S, C_v), per input cell.

Masses come from `ATOMIC_SPECIES` in `00_input/pw.in`, so custom isotopic masses are respected. Species labels (e.g. `Fe1`/`Fe2` with different magnetisations) stay attached to the atoms in supercells and ensemble configurations.

## QHA

For each volume V of the grid, the internal coordinates are relaxed at fixed cell, giving E_DFT(V). The harmonic vibrational free energy F_vib(V, T) is computed from the phonons on the requested `mesh`, excluding modes below `cutoff_frequency`. phonopy's QHA then minimises, at each temperature,

G(V; T, P) = E_DFT(V) + F_vib(V, T) + PV

with a fit to the `eos` equation of state, giving V(T, P). The volume of a requested state point is linearly interpolated on V(T).

The cell is always scaled isotropically, i.e. the volume changes at fixed cell shape. This is the right approximation for cubic systems; anisotropic cells would need an extension.

## Harmonic ensemble

At temperature T the harmonic density matrix is Gaussian in the normal coordinates. The procedure is:

1. **Supercell modes.** The dynamical matrix at Γ of the phonon supercell, D = Φ / √(m_i m_j), is diagonalised. This gives frequencies ω_ν and eigenvectors e_ν, i.e. every mode the supercell can describe.
2. **Variance of each mode.** The mass-weighted normal coordinate Q_ν is Gaussian with zero mean and variance

   σ_ν² = ħ / (2 ω_ν) · coth(ħ ω_ν / 2 k_B T)   (quantum, default)

   σ_ν² = k_B T / ω_ν²                          (classical, `classical: true`)

   At T = 0 the quantum formula gives the zero-point value ħ/(2ω). The classical one is meaningless at T = 0 and raises an error.
3. **Cartesian displacements.** They follow from u_i = Σ_ν e_{i,ν} Q_ν / √m_i. The `n_translations` (3) rigid translations, i.e. the modes with the smallest |ω|, are excluded.
4. **Imaginary modes.** With `imaginary: error` they stop the generation; with `abs`, |ω| is used.

`ensemble_info.json` reports, for each atom, the analytic mean square displacement Σ_ν e² σ² / m and the sampled one, with their mean relative deviation: a quick check that the sampling is correct.

The sampling agrees with the thermal displacements computed by phonopy (`run_thermal_displacements`); this is verified in the tests.

The **seed** of each ensemble is (`seed`, state-point index, ensemble index): ensembles are reproducible and independent of each other. Regeneration only happens if `displacements.npy` is missing. Note that force constants differing even very slightly can rotate the eigenvectors of degenerate modes; the same seed then produces different but statistically equivalent configurations.

### Antithetic sampling

With `antithetic: true` (default), configurations are generated in +u and −u pairs. In the average, terms odd in u cancel exactly, and the variance of the mean drops substantially for observables dominated by even terms, which is the typical case. This is the same scheme python-sscha uses by default.

### sscha backend

`backend: sscha` reproduces the original procedure (`GenerateEnsemble.py`):

1. `dynmat_gamma_from_phonopy.dat` is written from the force constants (a port of `matdyn.py`);
2. cellconstructor reads it, symmetrises it and applies `ForcePositiveDefinite`;
3. `sscha.Ensemble.generate` produces the configurations.

qhaflow only takes the displacements relative to cellconstructor's reference structure and applies them to its own equilibrium structure. `antithetic` is passed to sscha as `evenodd`; `classical`, `seed` and `imaginary` only affect the `native` backend.

## Averages and errors

For each ensemble, the mean of the observable and its standard error are reported, component by component.

**Pairs are detected from the displacements.** The +u/−u pairs are not assumed from the config: they are recognised in `displacements.npy`, whatever generated them. Pairs can be consecutive (native backend) or the two halves of the ensemble; the result is reported as `pairing` (`consecutive`, `halves` or `none`). If `antithetic` is `true` but no pairs are found, a warning is logged and the configurations are treated as independent.

- With pairs, the independent samples are the **pair means** ((O(+u) + O(−u))/2): the standard error is computed on these, not on single configurations, which are correlated in pairs.
- Without pairs, the error is std/√N over the configurations.

The `all` result combines every ensemble of the same state point. Several independent ensembles (`n_ensembles > 1`) also let you compare the spread between ensembles with the estimated error.

### Zero-field splitting tensor

With `tensor_3x3: true`, the following are computed on the **mean tensor** (not by averaging D and E of single configurations):

- the symmetric, traceless part of the tensor;
- the principal values, ordered as |D_xx| ≤ |D_yy| ≤ |D_zz|;
- D = 3/2 · D_zz and E = |D_xx − D_yy| / 2;
- the direction of the z axis;
- **bootstrap errors** `D_err` and `E_err`: the independent samples (pairs, or single configurations without pairs) are resampled with replacement `n_bootstrap` times, and D and E of the mean tensor are recomputed each time; the errors are the standard deviations of these values.

Resampling whole pairs keeps the +u/−u correlation: resampling single configurations would overestimate the error. The bootstrap is needed because D and E are non-linear functions of the mean tensor (eigenvalues), so the component-wise standard errors do not propagate to them directly.

Units are those of the file read by the parser (for pyzfs, those written in its XML: check them for your version).
