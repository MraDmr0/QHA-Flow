"""Calculation backends: how a task folder is written and how its results
are read. Two backends:

* ``qe``  : pw.in + run.sh, results in pw.out (Quantum ESPRESSO);
* ``ase`` : task.json + input.extxyz, computed in blocks by the MLIP worker
  (``qhaflow/mlip.py``), results in result.extxyz / result.json.

Reading functions pick the backend from the folder content (``task.json``
present -> ase), so a project can mix backends across stages.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .qe import pwoutput
from .qe.pwinput import write_pw_input

DONE = ".qhaflow_done"
QE_FILES = ("pw.in", "pw.out", "run.sh")
ASE_FILES = ("task.json", "input.extxyz", "result.extxyz", "result.json", "relax.traj",
             "relax.log", "error.log")


class QEBackend:
    kind = "qe"

    def __init__(self, name: str = "qe", spec=None):
        self.name = name
        self.spec = spec

    # ---- writing --------------------------------------------------------- #
    def write_input(self, ctx, stage: str, d: Path, atoms, calculation: str) -> None:
        cfg = ctx.cfg
        write_pw_input(d / "pw.in", ctx.template, atoms, calculation,
                       overrides=cfg.qe_overrides(stage), kpoints=cfg.qe.kpoints.get(stage),
                       outdir=cfg.qe.outdir)

    # ---- reading --------------------------------------------------------- #
    @staticmethod
    def is_converged(d: Path, calculation: str) -> bool:
        return pwoutput.is_converged(Path(d) / "pw.out", calculation)

    @staticmethod
    def has_output(d: Path) -> bool:
        return (Path(d) / "pw.out").is_file()

    @staticmethod
    def read_energy(d: Path) -> float:
        return pwoutput.read_energy(Path(d) / "pw.out")

    @staticmethod
    def read_forces(d: Path) -> np.ndarray:
        return pwoutput.read_forces(Path(d) / "pw.out")

    @staticmethod
    def read_final_structure(d: Path, ref):
        return pwoutput.read_final_structure(Path(d) / "pw.out", ref)

    @staticmethod
    def backup(d: Path) -> None:
        """Keep the old output as pw.out.N and remove the marker."""
        d = Path(d)
        out = d / "pw.out"
        if out.is_file():
            k = 1
            while (d / f"pw.out.{k}").exists():
                k += 1
            out.rename(d / f"pw.out.{k}")
        (d / DONE).unlink(missing_ok=True)


class ASEBackend:
    """MLIP (or any ASE calculator) computed by the worker in ``mlip.py``."""

    kind = "ase"

    def __init__(self, name: str, spec):
        self.name = name
        self.spec = spec                     # config.CalculatorConfig

    # ---- writing --------------------------------------------------------- #
    def write_input(self, ctx, stage: str, d: Path, atoms, calculation: str) -> None:
        from ase.io import write

        d = Path(d)
        a = atoms.copy()
        a.calc = None
        a.arrays.pop("qe_labels", None)      # string arrays are not needed by the worker
        if "qe_ifpos" not in a.arrays:
            a.set_array("qe_ifpos", np.ones((len(a), 3), int))
        write(d / "input.extxyz", a, format="extxyz")
        r = self.spec.relax
        task = {"calculation": calculation, "fmax": r.fmax, "max_steps": r.max_steps,
                "optimizer": r.optimizer, "pressure_GPa": r.pressure_GPa,
                "stage": stage, "calculator": self.name}
        (d / "task.json").write_text(json.dumps(task, indent=1))

    # ---- reading --------------------------------------------------------- #
    @staticmethod
    def _summary(d: Path) -> dict | None:
        f = Path(d) / "result.json"
        if not f.is_file():
            return None
        try:
            return json.loads(f.read_text())
        except json.JSONDecodeError:
            return None

    @classmethod
    def is_converged(cls, d: Path, calculation: str) -> bool:
        s = cls._summary(d)
        return bool(s and s.get("converged") and s.get("calculation") == calculation
                    and (Path(d) / "result.extxyz").is_file())

    @staticmethod
    def has_output(d: Path) -> bool:
        return (Path(d) / "result.extxyz").is_file() or (Path(d) / "relax.traj").is_file()

    @staticmethod
    def _result(d: Path):
        from ase.io import read

        return read(Path(d) / "result.extxyz")

    @classmethod
    def read_energy(cls, d: Path) -> float:
        return float(cls._result(d).get_potential_energy())

    @classmethod
    def read_forces(cls, d: Path) -> np.ndarray:
        return np.asarray(cls._result(d).get_forces(), float)

    @classmethod
    def read_final_structure(cls, d: Path, ref):
        res = cls._result(d)
        if len(res) != len(ref):
            raise ValueError(f"{d}: result has {len(res)} atoms, reference {len(ref)}")
        new = ref.copy()
        new.set_cell(res.cell[:], scale_atoms=False)
        new.set_positions(res.positions)
        return new

    @staticmethod
    def backup(d: Path) -> None:
        """Forget the result so the task is recomputed; relax.traj is kept,
        so an interrupted relax restarts from its last geometry."""
        d = Path(d)
        for name in ("result.extxyz", "result.json", "error.log", DONE):
            (d / name).unlink(missing_ok=True)


def for_dir(d: Path):
    """Backend that produced (or will produce) the results of folder ``d``."""
    return ASEBackend if (Path(d) / "task.json").is_file() else QEBackend
