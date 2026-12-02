#!/usr/bin/env python
"""Standalone ensemble generation with python-sscha (no qhaflow import, so it
can run in a separate conda environment). Same steps as GenerateEnsemble.py
of the original example.

usage: python sscha_generate.py DYN_PREFIX TEMPERATURE N_CONFIGS OUT.npy [EVENODD]
       DYN_PREFIX: dynamical matrix file DYN_PREFIX1 (QE format, Gamma only)
       EVENODD:    1/true (default) = +u/-u pairs, 0/false = independent configurations
Writes the displacements (N_CONFIGS, N_ATOMS, 3) in Angstrom.
"""
import inspect
import sys

import numpy as np
import cellconstructor.Phonons
import sscha.Ensemble


def main():
    prefix, temperature, n_configs, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    flag = sys.argv[5].strip().lower() if len(sys.argv) > 5 else "1"
    if flag not in ("1", "0", "true", "false"):
        sys.exit(f"EVENODD must be 1/0/true/false, got {sys.argv[5]!r}")
    evenodd = flag in ("1", "true")
    dyn = cellconstructor.Phonons.Phonons(prefix, nqirr=1)
    dyn.Symmetrize()
    dyn.ForcePositiveDefinite()
    ens = sscha.Ensemble.Ensemble(dyn, temperature)
    if "evenodd" in inspect.signature(ens.generate).parameters:
        ens.generate(n_configs, evenodd=evenodd)
    else:
        ens.generate(n_configs)
    ref = dyn.structure.coords
    u = np.array([s.coords - ref for s in ens.structures])
    np.save(out, u)
    print(f"sscha_generate: {u.shape[0]} configurations, {u.shape[1]} atoms -> {out}")


if __name__ == "__main__":
    main()
