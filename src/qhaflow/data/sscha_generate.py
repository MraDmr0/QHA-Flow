#!/usr/bin/env python
"""Standalone ensemble generation with python-sscha (no qhaflow import, so it
can run in a separate conda environment). Same steps as GenerateEnsemble.py
of the original example.

usage: python sscha_generate.py DYN_PREFIX TEMPERATURE N_CONFIGS OUT.npy
       DYN_PREFIX: dynamical matrix file DYN_PREFIX1 (QE format, Gamma only)
Writes the displacements (N_CONFIGS, N_ATOMS, 3) in Angstrom.
"""
import sys

import numpy as np
import cellconstructor.Phonons
import sscha.Ensemble


def main():
    prefix, temperature, n_configs, out, antithetic = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], bool(sys.argv[5])
    dyn = cellconstructor.Phonons.Phonons(prefix, nqirr=1)
    dyn.Symmetrize()
    dyn.ForcePositiveDefinite()
    ens = sscha.Ensemble.Ensemble(dyn, temperature)
    ens.generate(n_configs,evenodd=antithetic)
    ref = dyn.structure.coords
    u = np.array([s.coords - ref for s in ens.structures])
    np.save(out, u)
    print(f"sscha_generate: {u.shape[0]} configurations, {u.shape[1]} atoms -> {out}")


if __name__ == "__main__":
    main()
