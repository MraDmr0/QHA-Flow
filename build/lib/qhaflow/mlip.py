"""Machine-learned interatomic potentials (MLIP) for qhaflow.

This module is deliberately self-contained: it imports only numpy and ASE
(plus, lazily, the package of the chosen model), never the rest of qhaflow.
It can therefore run in its own Python environment, separate from phonopy.

Two uses:

1. **An ASE calculator from a short spec**, usable anywhere::

       from qhaflow.mlip import make_calculator
       calc = make_calculator("upet", model="pet-omat-l", device="cuda")
       calc = make_calculator("mace-mp", model="medium", default_dtype="float64")
       calc = make_calculator("my_package.my_module:build_calc", path="model.pt")

   In the MLIP environment, install qhaflow without its dependencies
   (``pip install --no-deps -e /path/to/qhaflow``), or just copy this file.

2. **The worker** that qhaflow runs inside SLURM jobs (or locally): it loads
   the model *once* and computes a whole block of tasks::

       python qhaflow_mlip.py --spec spec.json --manifest tasks.manifest --start 0 --count 500

Task folder protocol (written by qhaflow, read and written here):

* ``task.json``      {"calculation": "scf" | "relax" | "vc-relax", "fmax": ..., ...}
* ``input.extxyz``   starting structure (array ``qe_ifpos`` = fixed coordinates)
* ``relax.traj``     relaxation trajectory, used to restart an interrupted relax
* ``result.extxyz``  final structure with energy (eV), forces (eV/A), stress (eV/A^3)
* ``result.json``    summary: converged, energy, max force, steps, timing
* ``.qhaflow_done``  written only when the task converged
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

DONE = ".qhaflow_done"
GPA = 1.0 / 160.21766208          # 1 GPa in eV/A^3

# preset name -> (module or tuple of candidate modules, attribute, default kwargs);
# candidates are tried in order (the import path changed between package versions)
PRESETS = {
    "upet": (("upet.calculator", "upet.ase"), "UPETCalculator", {}),
    "pet-mad": ("pet_mad.calculator", "PETMADCalculator", {}),
    "mace-mp": ("mace.calculators", "mace_mp", {}),
    "mace-off": ("mace.calculators", "mace_off", {}),
    "mace": ("mace.calculators", "MACECalculator", {}),
    "sevennet": ("sevenn.calculator", "SevenNetCalculator", {}),
    "orb": ("orb_models.forcefield.calculator", "ORBCalculator", {}),
    "emt": ("ase.calculators.emt", "EMT", {}),
}


def make_calculator(name: str, /, **kwargs):
    """Return an ASE calculator.

    ``name`` is either a preset name (see ``PRESETS``: upet, pet-mad, mace-mp,
    mace-off, mace, sevennet, orb, emt) or ``"package.module:callable"``,
    any class or function returning an ASE calculator. ``kwargs`` are passed
    to it unchanged, e.g. ``make_calculator("upet", model="pet-omat-l",
    device="cuda")``.
    """
    if ":" in name:
        mod, _, attr = name.rpartition(":")
        defaults = {}
    elif name in PRESETS:
        mod, attr, defaults = PRESETS[name]
    else:
        raise ValueError(f"unknown MLIP '{name}': use one of {sorted(PRESETS)} "
                         "or 'package.module:callable'")
    candidates = mod if isinstance(mod, tuple) else (mod,)
    factory, errors = None, []
    for m in candidates:
        try:
            factory = getattr(importlib.import_module(m), attr)
            break
        except (ImportError, AttributeError) as exc:
            errors.append(f"{m}.{attr}: {exc}")
    if factory is None:
        raise ImportError(f"cannot import the calculator of MLIP '{name}' ({'; '.join(errors)}): "
                          f"is the model's package installed in this environment ({sys.executable})?")
    return factory(**{**defaults, **kwargs})


def calculator_from_spec(spec: dict):
    """spec = {"model": ..., "kwargs": {...}} as written by qhaflow."""
    return make_calculator(spec["model"], **(spec.get("kwargs") or {}))


# --------------------------------------------------------------------------- #
# one task
# --------------------------------------------------------------------------- #
def _apply_constraints(atoms):
    from ase.constraints import FixCartesian
    from ase.constraints import FixSymmetry

    atoms.set_constraint(FixSymmetry(atoms))
    ifpos = atoms.arrays.get("qe_ifpos")
    if ifpos is None or np.all(ifpos == 1):
        return
    cons = [FixCartesian(i, mask=[f == 0 for f in row]) for i, row in enumerate(ifpos)
            if np.any(row == 0)]
    atoms.set_constraint(cons)


def _optimizer(name: str):
    import ase.optimize as opt

    if not hasattr(opt, name):
        raise ValueError(f"unknown ASE optimizer '{name}'")
    return getattr(opt, name)


def _max_force(atoms) -> float:
    f = atoms.get_forces()                    # constrained components are zeroed by ASE
    return float(np.sqrt((f**2).sum(axis=1)).max()) if len(f) else 0.0


def run_task(d: Path, calc) -> dict:
    """Compute one task folder with an already-initialised calculator."""
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write

    d = Path(d)
    task = json.loads((d / "task.json").read_text())
    calc_type = task["calculation"]
    t0 = time.time()
    atoms = read(d / "input.extxyz")
    restarted = False
    traj = d / "relax.traj"
    if calc_type in ("relax", "vc-relax") and traj.is_file() and traj.stat().st_size > 0:
        try:                                     # restart an interrupted relax
            last = read(traj, index=-1)
            atoms.set_cell(last.cell, scale_atoms=False)
            atoms.set_positions(last.positions)
            restarted = True
        except Exception:
            pass
    _apply_constraints(atoms)
    atoms.calc = calc

    steps, converged = 0, True
    if calc_type in ("relax", "vc-relax"):
        from ase.io.trajectory import Trajectory

        fmax = float(task.get("fmax", 1e-3))
        max_steps = int(task.get("max_steps", 2000))
        obj = atoms
        if calc_type == "vc-relax":
            from ase.filters import FrechetCellFilter

            obj = FrechetCellFilter(atoms, scalar_pressure=float(task.get("pressure_GPa", 0.0)) * GPA)
        opt = _optimizer(task.get("optimizer", "BFGS"))(obj, logfile=str(d / "relax.log"))
        with Trajectory(str(traj), "a" if restarted else "w", atoms) as tr:
            opt.attach(tr)
            res = opt.run(fmax=fmax, steps=max_steps)
        steps = opt.get_number_of_steps()
        converged = bool(res) if isinstance(res, (bool, np.bool_)) else _max_force(atoms) <= fmax

    energy = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    try:
        err = calc.get_forces_uncertainty(atoms)
        if err > fmax:
            warnings.warn(f"The MLIP force uncertainty {err} eV/A is larger than the required accuracy {fmax} eV/A")
    except:
        pass # no control of force unceratinty

    try:
        stress = atoms.get_stress(voigt=True)
    except Exception:                            # model without stress: fine for scf/relax
        if calc_type == "vc-relax":
            raise
        stress = None
    out = atoms.copy()
    out.set_constraint()
    out.calc = SinglePointCalculator(out, energy=energy, forces=forces, stress=stress)
    write(d / "result.extxyz", out, format="extxyz")
    summary = {
        "calculation": calc_type, "converged": converged, "energy_eV": energy,
        "max_force_eV_A": _max_force(atoms), "steps": steps, "restarted": restarted,
        "volume_A3": float(out.get_volume()),
        "pressure_GPa": None if stress is None else float(-np.mean(stress[:3]) / GPA),
        "seconds": time.time() - t0,
    }
    (d / "result.json").write_text(json.dumps(summary, indent=1))
    if converged:
        (d / DONE).touch()
    return summary


# --------------------------------------------------------------------------- #
# worker
# --------------------------------------------------------------------------- #
def run_block(dirs, spec: dict, log=print) -> int:
    """Load the model once and run every unfinished task in ``dirs``.
    Returns the number of tasks that failed or did not converge."""
    todo = [Path(d) for d in dirs if not (Path(d) / DONE).exists()]
    log(f"qhaflow-mlip: {len(todo)} task(s) to run, model {spec.get('model')} "
        f"{spec.get('kwargs') or ''} (python {sys.executable})")
    if not todo:
        return 0
    t0 = time.time()
    calc = calculator_from_spec(spec)
    log(f"qhaflow-mlip: model loaded in {time.time() - t0:.1f} s")
    bad = 0
    for i, d in enumerate(todo, 1):
        try:
            s = run_task(d, calc)
            ok = s["converged"]
            log(f"[{i}/{len(todo)}] {d}: {s['calculation']} E = {s['energy_eV']:.6f} eV, "
                f"fmax = {s['max_force_eV_A']:.2e}, steps = {s['steps']}, "
                f"{s['seconds']:.1f} s{'' if ok else '  NOT CONVERGED'}")
        except Exception:
            ok = False
            (d / "error.log").write_text(traceback.format_exc())
            log(f"[{i}/{len(todo)}] {d}: FAILED, see {d / 'error.log'}")
        bad += not ok
    log(f"qhaflow-mlip: done in {time.time() - t0:.1f} s, {bad} failed/unconverged")
    return bad


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="qhaflow MLIP worker")
    p.add_argument("--spec", required=True, help="JSON file {model, kwargs}")
    p.add_argument("--manifest", help="file with one task folder per line")
    p.add_argument("--start", type=int, default=0, help="first line of the manifest (0-based)")
    p.add_argument("--count", type=int, default=0, help="number of lines (0 = until the end)")
    p.add_argument("dirs", nargs="*", help="task folders (instead of --manifest)")
    a = p.parse_args(argv)
    dirs = list(a.dirs)
    if a.manifest:
        lines = [l.strip() for l in Path(a.manifest).read_text().splitlines() if l.strip()]
        dirs += lines[a.start: a.start + a.count] if a.count else lines[a.start:]
    spec = json.loads(Path(a.spec).read_text())
    run_block(dirs, spec, log=lambda m: print(m, flush=True))
    return 0          # failures are detected by qhaflow from the task folders


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    sys.exit(main())
