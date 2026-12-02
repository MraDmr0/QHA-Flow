"""Supercell Gamma-point normal modes and the QE-like dynamical matrix file
used by cellconstructor / python-sscha (port of the example's matdyn.py).

Internally FC are in eV/A^2 and masses in amu; the file is written in QE
units (bohr, Ry/bohr^2, Ry atomic mass units = amu * AMU_TO_ME / 2), exactly
as the original script did with phonopy's QE interface.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

from .constants import AMU, AMU_TO_ME, ANG, BOHR_ANG, EV, EV_ANG2_TO_RY_BOHR2, THZ_TO_CM

# eV / (A^2 amu)  ->  s^-2
_OMEGA2_SI = EV / (ANG**2 * AMU)


def supercell_gamma_modes(fc: np.ndarray, masses: np.ndarray):
    """Diagonalise the mass-weighted supercell force constants.

    Parameters
    ----------
    fc : (N, N, 3, 3) eV/A^2, full supercell force constants
    masses : (N,) amu

    Returns
    -------
    omega2 : (3N,) eigenvalues in s^-2 (negative = imaginary)
    evecs  : (3N, 3N) columns are orthonormal mass-weighted eigenvectors
    """
    n = len(masses)
    phi = fc.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    m = np.repeat(masses, 3)
    dyn = phi / np.sqrt(np.outer(m, m))
    dyn = 0.5 * (dyn + dyn.T)
    w2, v = np.linalg.eigh(dyn)
    return w2 * _OMEGA2_SI, v


def omega2_to_thz(omega2: np.ndarray) -> np.ndarray:
    return np.sign(omega2) * np.sqrt(np.abs(omega2)) / (2 * np.pi) / 1e12


def write_qe_gamma_dynmat(path: str | Path, phonon) -> None:
    sc = phonon.supercell
    fc = phonon.force_constants
    if fc.shape[0] != fc.shape[1]:
        raise ValueError("full force constants are required")
    lattice = np.asarray(sc.cell) / BOHR_ANG                    # bohr
    symbols = list(sc.symbols)
    masses = np.asarray(sc.masses)
    nat = len(symbols)

    type_map: "OrderedDict[str, list]" = OrderedDict()
    for s, m in zip(symbols, masses):
        type_map.setdefault(s, []).append(m)
    species = [(i + 1, s, np.mean(ms) * AMU_TO_ME / 2) for i, (s, ms) in enumerate(type_map.items())]
    sym_to_type = {s: i for i, s, _ in species}

    celldm1 = np.linalg.norm(lattice[0])
    alat_pos = (np.asarray(sc.scaled_positions) @ lattice) / celldm1
    fc_qe = fc * EV_ANG2_TO_RY_BOHR2

    w2, v = supercell_gamma_modes(fc, masses)
    freqs = omega2_to_thz(w2)

    with open(path, "w") as f:
        f.write("Dynamical matrix file\nfrom phonopy (qhaflow)\n")
        f.write(f"{len(species):3d}{nat:5d}{0:4d}{celldm1:12.7f}" + f"{0.0:12.7f}" * 5 + "\n")
        f.write("Basis vectors\n")
        for row in lattice / celldm1:
            f.write(f"{row[0]:15.9f} {row[1]:15.9f} {row[2]:15.9f}\n")
        for itype, sym, mass in species:
            f.write(f"{itype:12d}  '{sym:<2s}    '{mass:17.11f}     \n")
        for i in range(nat):
            x, y, z = alat_pos[i]
            f.write(f"{i + 1:5d}{sym_to_type[symbols[i]]:5d} {x:13.10f} {y:13.10f} {z:13.10f}\n")
        f.write("\n     Dynamical  Matrix in cartesian axes\n\n")
        f.write("     q = (    0.000000000   0.000000000   0.000000000 ) \n\n")
        for i in range(nat):
            for j in range(nat):
                f.write(f"{i + 1:5d} {j + 1:5d}\n")
                for a in range(3):
                    f.write(" " + "  ".join(f"{fc_qe[i, j, a, b]:11.8f} {0.0:11.8f}" for b in range(3)) + "\n")
        f.write("\n     Diagonalizing the dynamical matrix\n\n")
        f.write("     q = (    0.000000000   0.000000000   0.000000000 ) \n\n")
        f.write(" " + "*" * 74 + "\n")
        for mode in range(3 * nat):
            nu = freqs[mode]
            f.write(f"     freq ({mode + 1:4d}) = {nu:11.6f} [THz] = {nu * THZ_TO_CM:11.6f} [cm-1]\n")
            e = v[:, mode].reshape(nat, 3)
            for iat in range(nat):
                ex, ey, ez = e[iat]
                f.write(f" ({ex:9.6f} {0.0:9.6f} {ey:9.6f} {0.0:9.6f} {ez:9.6f} {0.0:9.6f} ) \n")
        f.write(" " + "*" * 74 + "\n")
