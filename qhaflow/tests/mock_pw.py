#!/usr/bin/env python3
"""Fake pw.x for tests: reads pw.in, computes EMT energies/forces with ASE and
writes a pw.x-like output (Ry, bohr) with the lines qhaflow parses.

Usage (like pw.x):  mock_pw.py -in pw.in > pw.out
Env MOCK_FAIL_PATTERN: tasks whose path contains it fail the first time.
"""

import os
import sys
from pathlib import Path

import numpy as np
from ase.calculators.emt import EMT
from ase.filters import FrechetCellFilter
from ase.io import read
from ase.optimize import BFGS

from qhaflow.qe.pwinput import fortran_to_str, parse_pw_input

RY = 13.605693122994
BOHR = 0.529177210903


def header(atoms):
    alat = np.linalg.norm(atoms.cell[0]) / BOHR
    print("     Program PWSCF (mock) starts")
    print(f"     lattice parameter (alat)  = {alat:12.4f}  a.u.")
    print(f"     number of atoms/cell      = {len(atoms):12d}")
    return alat


def scf_block(atoms):
    e = atoms.get_potential_energy()
    f = atoms.get_forces()
    print("     convergence has been achieved in   5 iterations")
    print(f"!    total energy              = {e / RY:17.8f} Ry")
    print("     Forces acting on atoms (cartesian axes, Ry/au):\n")
    for i, fi in enumerate(f * BOHR / RY):
        print(f"     atom {i + 1:4d} type  1   force = {fi[0]:14.8f}{fi[1]:14.8f}{fi[2]:14.8f}")
    print("     The non-local contrib.  to forces")
    for i in range(len(atoms)):
        print(f"     atom {i + 1:4d} type  1   force = {99.0:14.8f}{99.0:14.8f}{99.0:14.8f}")
    print()


def main():
    inp = sys.argv[sys.argv.index("-in") + 1]
    pat = os.environ.get("MOCK_FAIL_PATTERN")
    if pat and pat in str(Path.cwd()) and not Path(".mock_failed").exists():
        Path(".mock_failed").touch()
        print("mock: simulated crash")
        sys.exit(1)
    tpl = parse_pw_input(inp)
    calc = fortran_to_str(tpl.get("CONTROL", "calculation", "'scf'"))
    atoms = read(inp, format="espresso-in")
    atoms.calc = EMT()
    alat = header(atoms)
    if calc == "scf":
        scf_block(atoms)
    elif calc in ("relax", "vc-relax"):
        fthr = float(fortran_to_str(tpl.get("CONTROL", "forc_conv_thr", "1d-3")).replace("d", "e"))
        fmax = fthr * RY / BOHR
        obj = FrechetCellFilter(atoms) if calc == "vc-relax" else atoms
        opt = BFGS(obj, logfile=None)
        scf_block(atoms)
        for _ in opt.irun(fmax=fmax, steps=200):
            scf_block(atoms)
        print("     bfgs converged in  10 scf cycles and   9 bfgs steps")
        print("     End of BFGS Geometry Optimization\n")
        print("Begin final coordinates")
        if calc == "vc-relax":
            print(f"     new unit-cell volume = {atoms.get_volume() / BOHR**3:12.4f} a.u.^3\n")
            print(f"CELL_PARAMETERS (alat= {alat:12.8f})")
            for v in atoms.cell[:] / (alat * BOHR):
                print(f"  {v[0]:14.9f}{v[1]:14.9f}{v[2]:14.9f}")
            print()
        print("ATOMIC_POSITIONS (crystal)")
        for s, p in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions(wrap=False)):
            print(f"{s}  {p[0]:16.10f}{p[1]:16.10f}{p[2]:16.10f}")
        print("End final coordinates\n")
        if calc == "vc-relax":
            scf_block(atoms)
    print("     JOB DONE.")


if __name__ == "__main__":
    main()
