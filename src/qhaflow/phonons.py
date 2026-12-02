"""Finite-displacement phonons with phonopy (QE forces).

Units inside this module are phonopy's default ones: Angstrom, eV, amu, THz.
QE forces are converted from Ry/bohr when they are read.

Folder layout produced by :func:`prepare`::

    <phonon_dir>/
        unitcell.json            equilibrium structure (labels, masses, ...)
        phonopy_disp.yaml        phonopy displacement dataset
        disp-000/pw.in ...       one SCF per displaced supercell

and by :func:`collect`::

        phonopy_params.yaml      dataset + forces (phonopy.load() compatible)
        force_constants.npy      full FC (N_sc, N_sc, 3, 3) in eV/A^2
        FORCE_SETS, FORCE_CONSTANTS
        gamma_frequencies.dat    THz and cm^-1 at Gamma of the supercell
        thermal_properties.yaml
        dynmat_gamma_from_phonopy.dat   QE-like dynmat (only for the sscha backend)
        phonon_check.json        validation summary
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import phonopy
from phonopy import Phonopy
from phonopy.file_IO import write_FORCE_CONSTANTS, write_FORCE_SETS

from .config import Config
from .constants import THZ_TO_CM
from .qe import pwoutput
from .qe.pwinput import PWTemplate, write_pw_input
from .structures import ase_to_phonopy, load_atoms, phonopy_to_ase, save_atoms, supercell_atoms


def build_phonopy(atoms, cfg: Config) -> Phonopy:
    # primitive_matrix='P': thermal properties per *input cell*, consistent
    # with the electronic energy E(V) of the same cell (phonopy 4 defaults to
    # 'auto', which would silently reduce a perfect crystal to its primitive).
    return Phonopy(
        ase_to_phonopy(atoms),
        supercell_matrix=cfg.supercell_matrix(),
        primitive_matrix="P",
        symprec=cfg.phonons.symprec,
    )


def disp_dirs(phonon_dir: Path) -> list[Path]:
    return sorted(p for p in Path(phonon_dir).glob("disp-*") if p.is_dir())


def prepare(phonon_dir: Path, atoms, template: PWTemplate, cfg: Config, stage: str,
            write_task) -> list[Path]:
    """Generate displacements and one SCF input per displaced supercell.

    ``write_task(task_dir)`` writes the run.sh of each task.
    """
    phonon_dir = Path(phonon_dir)
    phonon_dir.mkdir(parents=True, exist_ok=True)
    save_atoms(atoms, phonon_dir / "unitcell.json")
    phonon = build_phonopy(atoms, cfg)
    phonon.generate_displacements(distance=cfg.phonons.displacement, is_plusminus="auto")
    phonon.save(phonon_dir / "phonopy_disp.yaml")
    sc_ref = supercell_atoms(phonon, atoms)
    tasks = []
    width = max(3, len(str(len(phonon.supercells_with_displacements))))
    for i, sc in enumerate(phonon.supercells_with_displacements):
        d = phonon_dir / f"disp-{i:0{width}d}"
        d.mkdir(exist_ok=True)
        write_pw_input(d / "pw.in", template, phonopy_to_ase(sc, sc_ref), "scf",
                       overrides=cfg.qe_overrides(stage), kpoints=cfg.qe.kpoints.get(stage),
                       outdir=cfg.qe.outdir)
        write_task(d)
        tasks.append(d)
    return tasks


def load_phonopy_with_forces(phonon_dir: Path, cfg: Config) -> Phonopy:
    phonon_dir = Path(phonon_dir)
    params = phonon_dir / "phonopy_params.yaml"
    if params.is_file():
        ph = phonopy.load(params, primitive_matrix="P", produce_fc=False,
                          symprec=cfg.phonons.symprec)
    else:
        ph = phonopy.load(phonon_dir / "phonopy_disp.yaml", primitive_matrix="P",
                          produce_fc=False, symprec=cfg.phonons.symprec)
        forces = [pwoutput.read_forces(d / "pw.out") for d in disp_dirs(phonon_dir)]
        n_expected = len(ph.dataset["first_atoms"])
        if len(forces) != n_expected:
            raise RuntimeError(f"{phonon_dir}: {len(forces)} force sets, expected {n_expected}")
        ph.forces = np.array(forces)
    ph.produce_force_constants(calculate_full_force_constants=True, show_drift=False)
    if cfg.phonons.symmetrize_fc:
        ph.symmetrize_force_constants()
    return ph


def gamma_check(freqs: np.ndarray, cfg: Config) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) from the Gamma frequencies of the supercell."""
    errors, warnings = [], []
    order = np.argsort(np.abs(freqs))
    acoustic = freqs[order[:3]]
    if np.any(np.abs(acoustic) > cfg.phonons.acoustic_tolerance):
        warnings.append(f"acoustic modes at Gamma not ~0: {np.round(acoustic, 4).tolist()} THz")
    rest = np.delete(freqs, order[:3])
    imag = rest[rest < -cfg.phonons.imaginary_tolerance]
    if imag.size:
        msg = f"{imag.size} imaginary mode(s) at Gamma, lowest {imag.min():.4f} THz"
        (errors if cfg.phonons.fail_on_imaginary else warnings).append(msg)
    return errors, warnings


def collect(phonon_dir: Path, cfg: Config, write_thermal: bool = True,
            write_dynmat: bool = False) -> dict:
    phonon_dir = Path(phonon_dir)
    ph = load_phonopy_with_forces(phonon_dir, cfg)
    ph.save(phonon_dir / "phonopy_params.yaml",
            settings={"force_sets": True, "displacements": True, "force_constants": False})
    np.save(phonon_dir / "force_constants.npy", ph.force_constants)
    write_FORCE_SETS(ph.dataset, filename=str(phonon_dir / "FORCE_SETS"))
    write_FORCE_CONSTANTS(ph.force_constants, filename=str(phonon_dir / "FORCE_CONSTANTS"))

    # Gamma of the supercell = all the modes the supercell can describe
    from .dynmat import omega2_to_thz, supercell_gamma_modes
    w2, _ = supercell_gamma_modes(ph.force_constants, np.asarray(ph.supercell.masses))
    freqs = omega2_to_thz(w2)
    np.savetxt(phonon_dir / "gamma_frequencies.dat",
               np.column_stack([np.arange(1, len(freqs) + 1), freqs, freqs * THZ_TO_CM]),
               fmt=["%6d", "%14.6f", "%14.4f"], header="mode  nu[THz]  nu[cm^-1]  (Gamma point of the supercell)")
    errors, warnings = gamma_check(freqs, cfg)

    summary = {"n_atoms": len(ph.supercell), "n_displacements": len(ph.dataset["first_atoms"]),
               "min_frequency_THz": float(freqs.min()), "errors": errors, "warnings": warnings}

    if write_thermal:
        p = cfg.phonons
        ph.run_mesh(p.mesh, is_gamma_center=True)
        ph.run_thermal_properties(t_min=p.t_min, t_max=p.t_max, t_step=p.t_step,
                                  cutoff_frequency=p.cutoff_frequency)
        ph.write_yaml_thermal_properties(filename=phonon_dir / "thermal_properties.yaml")

    if write_dynmat:
        from .dynmat import write_qe_gamma_dynmat
        write_qe_gamma_dynmat(phonon_dir / "dynmat_gamma_from_phonopy.dat", ph)
    (phonon_dir / "phonon_check.json").write_text(json.dumps(summary, indent=2))
    return summary


def supercell_equilibrium(phonon_dir: Path, cfg: Config):
    """Equilibrium supercell (ASE, with QE labels) of a phonon folder."""
    unit = load_atoms(Path(phonon_dir) / "unitcell.json")
    ph = build_phonopy(unit, cfg)
    return supercell_atoms(ph, unit)


# --------------------------------------------------------------------------- #
# adoption of phonon folders written by the original scripts
# --------------------------------------------------------------------------- #
def _legacy_forces(d: Path) -> np.ndarray:
    """Forces (Ry/bohr) of one displaced supercell: pw.out (QE) or the
    QE-like '<prefix>-forces.out' written by the GPAW scripts."""
    if (d / "pw.out").is_file():
        return pwoutput.read_forces(d / "pw.out", unit="ry_bohr")
    files = sorted(d.glob("*-forces.out"))
    if not files:
        raise FileNotFoundError(f"{d}: no pw.out or *-forces.out")
    rows = []
    for line in files[0].read_text().splitlines():
        if line.lstrip().startswith("#") or "force" not in line or "=" not in line:
            continue
        rows.append([float(x) for x in line.split("=")[-1].split()[:3]])
    return np.array(rows)


def adopt_legacy(legacy_dir: Path, pdir: Path, template: PWTemplate, cfg: Config,
                 write_dynmat: bool) -> str:
    """Build qhaflow's phonon outputs (unitcell.json, force_constants.npy, ...)
    from a phonon folder of the original scripts.

    The old scripts used phonopy's QE interface: lengths in bohr, forces in
    Ry/bohr, so FORCE_CONSTANTS are in Ry/bohr^2 and are converted here.
    """
    from phonopy.file_IO import parse_FORCE_CONSTANTS

    from .constants import BOHR_ANG, RY_EV
    from .qe.pwinput import read_structure_with_template

    legacy_dir, pdir = Path(legacy_dir), Path(pdir)
    atoms = read_structure_with_template(legacy_dir / "pw.in", template)
    if (legacy_dir / "FORCE_CONSTANTS").is_file():
        fc_ry = parse_FORCE_CONSTANTS(str(legacy_dir / "FORCE_CONSTANTS"))
        source = "FORCE_CONSTANTS"
    else:
        disp_yaml = legacy_dir / "phonopy_disp.yaml"
        dirs = sorted(p for p in legacy_dir.iterdir()
                      if p.is_dir() and (p.name.startswith("supercell-") or p.name.startswith("disp-")))
        if not disp_yaml.is_file() or not dirs:
            raise FileNotFoundError(f"{legacy_dir}: neither FORCE_CONSTANTS nor "
                                    "phonopy_disp.yaml + supercell-*/ found")
        ph_old = phonopy.load(disp_yaml, primitive_matrix="P", produce_fc=False,
                              symprec=cfg.phonons.symprec)
        n = len(ph_old.dataset["first_atoms"])
        if len(dirs) != n:
            raise RuntimeError(f"{legacy_dir}: {len(dirs)} displacement folders, {n} expected")
        ph_old.forces = np.array([_legacy_forces(d) for d in dirs])
        ph_old.produce_force_constants(calculate_full_force_constants=True, show_drift=False)
        ph_old.symmetrize_force_constants()
        fc_ry = ph_old.force_constants
        source = f"{n} force sets in {dirs[0].name}..."
    fc = np.asarray(fc_ry) * RY_EV / BOHR_ANG**2          # -> eV/A^2

    ph = build_phonopy(atoms, cfg)
    n_sc = len(ph.supercell)
    if fc.shape != (n_sc, n_sc, 3, 3):
        raise RuntimeError(f"{legacy_dir}: force constants of shape {fc.shape}, expected "
                           f"({n_sc}, {n_sc}, 3, 3); is phonons.supercell_matrix the same?")
    ph.force_constants = fc
    pdir.mkdir(parents=True, exist_ok=True)
    save_atoms(atoms, pdir / "unitcell.json")
    np.save(pdir / "force_constants.npy", fc)
    from .dynmat import omega2_to_thz, supercell_gamma_modes
    freqs = omega2_to_thz(supercell_gamma_modes(fc, np.asarray(ph.supercell.masses))[0])
    np.savetxt(pdir / "gamma_frequencies.dat",
               np.column_stack([np.arange(1, len(freqs) + 1), freqs, freqs * THZ_TO_CM]),
               fmt=["%6d", "%14.6f", "%14.4f"], header="mode  nu[THz]  nu[cm^-1]  (adopted)")
    errors, warnings = gamma_check(freqs, cfg)
    (pdir / "phonon_check.json").write_text(json.dumps(
        {"adopted_from": str(legacy_dir), "source": source, "n_atoms": n_sc,
         "min_frequency_THz": float(freqs.min()), "errors": errors, "warnings": warnings}, indent=2))
    if write_dynmat:
        from .dynmat import write_qe_gamma_dynmat
        write_qe_gamma_dynmat(pdir / "dynmat_gamma_from_phonopy.dat", ph)
    msg = f"{legacy_dir.name}/Phonons -> {pdir} (from {source})"
    if errors or warnings:
        msg += "; CHECK: " + "; ".join(errors + warnings)
    return msg
