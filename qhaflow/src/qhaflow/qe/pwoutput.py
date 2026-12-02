"""Minimal, robust parser for pw.x output files.

Only what the workflow needs: completion/convergence flags, the last total
energy, the last force block (Ry/bohr, only the *total* forces, not the
verbosity='high' decompositions) and the final geometry of relax/vc-relax.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms

from ..constants import BOHR_ANG, RY_EV

_ENERGY_RE = re.compile(r"^!\s+total energy\s+=\s+([-\d.]+)\s+Ry", re.M)
_FORCE_HDR = "Forces acting on atoms"
_FORCE_RE = re.compile(r"atom\s+(\d+)\s+type\s+\d+\s+force\s+=\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)\s+([-\d.Ee+]+)")
_NAT_RE = re.compile(r"number of atoms/cell\s+=\s+(\d+)")


@dataclass
class PWStatus:
    exists: bool = False
    job_done: bool = False
    scf_converged: bool = False
    scf_failed: bool = False
    relax_converged: bool = False
    final_coords: bool = False
    max_steps_reached: bool = False


def status(path: str | Path) -> PWStatus:
    path = Path(path)
    st = PWStatus()
    if not path.is_file():
        return st
    txt = path.read_text(errors="replace")
    st.exists = True
    st.job_done = "JOB DONE" in txt
    st.scf_converged = "convergence has been achieved" in txt
    st.scf_failed = "convergence NOT achieved" in txt
    low = txt.lower()
    st.final_coords = "End final coordinates" in txt
    st.max_steps_reached = "maximum number of steps has been reached" in low
    st.relax_converged = ("bfgs converged" in low) or (
        "end of bfgs geometry optimization" in low and not st.max_steps_reached)
    return st


def is_converged(path: str | Path, calculation: str) -> bool:
    st = status(path)
    if not (st.exists and st.job_done) or st.scf_failed:
        return False
    if calculation == "scf":
        return st.scf_converged
    if calculation in ("relax", "vc-relax"):
        return st.relax_converged and st.final_coords
    raise ValueError(calculation)


def read_nat(txt: str) -> int:
    m = _NAT_RE.search(txt)
    if not m:
        raise ValueError("cannot find 'number of atoms/cell' in pw.x output")
    return int(m.group(1))


def read_energy(path: str | Path) -> float:
    """Last total energy, in eV."""
    txt = Path(path).read_text(errors="replace")
    vals = _ENERGY_RE.findall(txt)
    if not vals:
        raise ValueError(f"{path}: no '!    total energy' line")
    return float(vals[-1]) * RY_EV


def read_forces(path: str | Path, unit: str = "ev_ang") -> np.ndarray:
    """Last block of total forces. unit: 'ev_ang' (default) or 'ry_bohr'."""
    txt = Path(path).read_text(errors="replace")
    nat = read_nat(txt)
    idx = txt.rfind(_FORCE_HDR)
    if idx < 0:
        raise ValueError(f"{path}: no force block (tprnfor = .true. missing?)")
    forces = np.zeros((nat, 3))
    found = 0
    for m in _FORCE_RE.finditer(txt, idx):
        i = int(m.group(1)) - 1
        forces[i] = [float(m.group(k)) for k in (2, 3, 4)]
        found += 1
        if found == nat:
            break
    if found != nat:
        raise ValueError(f"{path}: found {found} force lines, expected {nat}")
    if unit == "ry_bohr":
        return forces
    return forces * RY_EV / BOHR_ANG


def _parse_cell(lines, header: str, alat_bohr: float | None) -> np.ndarray:
    m = re.search(r"alat\s*=\s*([-\d.]+)", header)
    vecs = np.array([[float(x) for x in l.split()[:3]] for l in lines[:3]])
    h = header.lower()
    if m:
        return vecs * float(m.group(1)) * BOHR_ANG
    if "angstrom" in h:
        return vecs
    if "bohr" in h:
        return vecs * BOHR_ANG
    if alat_bohr is None:
        raise ValueError("CELL_PARAMETERS in alat units but alat unknown")
    return vecs * alat_bohr * BOHR_ANG


def read_final_structure(path: str | Path, reference: Atoms) -> Atoms:
    """Final geometry of a relax / vc-relax.

    ``reference`` supplies cell (for fixed-cell relax), atom order, labels,
    masses and if_pos. Positions are taken from the 'Begin/End final
    coordinates' block; if absent (interrupted run), from the last
    ATOMIC_POSITIONS block printed.
    """
    txt = Path(path).read_text(errors="replace")
    nat = len(reference)
    m_alat = re.search(r"lattice parameter \(alat\)\s+=\s+([-\d.]+)\s+a\.u\.", txt)
    alat = float(m_alat.group(1)) if m_alat else None

    if "Begin final coordinates" in txt:
        block = txt[txt.rfind("Begin final coordinates"):]
        block = block[: block.find("End final coordinates")]
    else:
        k = txt.rfind("ATOMIC_POSITIONS")
        if k < 0:
            raise ValueError(f"{path}: no geometry found")
        c = txt.rfind("CELL_PARAMETERS", 0, k)
        block = txt[c if c >= 0 and k - c < 2000 else k:]
    lines = block.splitlines()

    cell = reference.cell[:].copy()
    for j, l in enumerate(lines):
        if l.strip().startswith("CELL_PARAMETERS"):
            cell = _parse_cell(lines[j + 1: j + 4], l, alat)
            break

    pos = None
    for j, l in enumerate(lines):
        if l.strip().startswith("ATOMIC_POSITIONS"):
            hdr = l.lower()
            rows = []
            for r in lines[j + 1:]:
                tok = r.split()
                if len(tok) < 4:
                    break
                rows.append([float(x) for x in tok[1:4]])
                if len(rows) == nat:
                    break
            pos = np.array(rows)
            if len(pos) != nat:
                raise ValueError(f"{path}: {len(pos)} positions, expected {nat}")
            if "crystal" in hdr:
                pos = pos @ cell
            elif "bohr" in hdr:
                pos = pos * BOHR_ANG
            elif "alat" in hdr:
                if alat is None:
                    raise ValueError("positions in alat units but alat unknown")
                pos = pos * alat * BOHR_ANG
            break
    if pos is None:
        raise ValueError(f"{path}: ATOMIC_POSITIONS not found in final block")
    new = reference.copy()
    new.set_cell(cell, scale_atoms=False)
    new.set_positions(pos)
    return new
