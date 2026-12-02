"""Structure helpers: ASE <-> phonopy conversion and lossless JSON storage
(cell, positions, QE labels, masses, if_pos)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ase import Atoms
from phonopy.structure.atoms import PhonopyAtoms


def save_atoms(atoms: Atoms, path: str | Path) -> None:
    data = {
        "symbols": atoms.get_chemical_symbols(),
        "cell": atoms.cell[:].tolist(),
        "positions": atoms.positions.tolist(),
        "masses": atoms.get_masses().tolist(),
        "labels": [str(x) for x in atoms.arrays.get("qe_labels", atoms.get_chemical_symbols())],
        "ifpos": np.asarray(atoms.arrays.get("qe_ifpos", np.ones((len(atoms), 3), int))).tolist(),
    }
    Path(path).write_text(json.dumps(data))


def load_atoms(path: str | Path) -> Atoms:
    d = json.loads(Path(path).read_text())
    atoms = Atoms(d["symbols"], positions=d["positions"], cell=d["cell"], pbc=True)
    atoms.set_masses(d["masses"])
    atoms.set_array("qe_labels", np.array(d["labels"], dtype="<U16"))
    atoms.set_array("qe_ifpos", np.array(d["ifpos"], dtype=int))
    return atoms


def ase_to_phonopy(atoms: Atoms) -> PhonopyAtoms:
    return PhonopyAtoms(
        symbols=atoms.get_chemical_symbols(),
        cell=atoms.cell[:],
        scaled_positions=atoms.get_scaled_positions(wrap=False),
        masses=atoms.get_masses(),
    )


def phonopy_to_ase(patoms: PhonopyAtoms, template_atoms: Atoms) -> Atoms:
    """Convert a phonopy (super)cell back to ASE, carrying labels/masses/if_pos.

    ``template_atoms`` must already have the same atom order (e.g. the ASE
    version of the phonopy supercell built by :func:`supercell_atoms`).
    """
    atoms = template_atoms.copy()
    atoms.set_cell(patoms.cell, scale_atoms=False)
    atoms.set_positions(np.asarray(patoms.positions))
    return atoms


def supercell_atoms(phonon, unit: Atoms) -> Atoms:
    """ASE copy of ``phonon.supercell`` with QE arrays mapped from the unit cell."""
    sc = phonon.supercell
    u2u = sc.u2u_map
    idx = np.array([u2u[int(s)] for s in sc.s2u_map])
    atoms = Atoms(list(sc.symbols), positions=sc.positions, cell=sc.cell, pbc=True)
    atoms.set_masses(np.asarray(sc.masses))
    atoms.set_array("qe_labels", np.asarray(unit.arrays["qe_labels"])[idx])
    atoms.set_array("qe_ifpos", np.asarray(unit.arrays["qe_ifpos"])[idx])
    return atoms
