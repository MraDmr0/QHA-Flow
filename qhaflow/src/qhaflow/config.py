"""YAML configuration -> typed dataclasses, with validation of unknown keys."""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass
class ProjectConfig:
    input: str = "00_input/pw.in"     # full pw.x input: parameters + structure


@dataclass
class QEConfig:
    # command run inside each task directory; must read pw.in and write pw.out
    command: str = "srun pw.x -in pw.in > pw.out"
    outdir: str = "./tmp"             # scratch, relative to the task directory
    cleanup_outdir: bool = True       # rm -rf outdir after a successful task
    # glob patterns, relative to outdir, of files that survive the cleanup
    # (e.g. ["*.xml"] keeps scf.xml and pyzfs' zfs.xml; "**/" descends into subfolders)
    keep_in_outdir: list = field(default_factory=list)
    # namelist overrides; keys: 'all' or a stage name -> {namelist: {key: value}}
    overrides: dict = field(default_factory=dict)
    # K_POINTS override per stage name, e.g. {volumes_phonons: "gamma"}
    kpoints: dict = field(default_factory=dict)


@dataclass
class VcRelaxConfig:
    enabled: bool = True              # False: the input structure is V_DFT


@dataclass
class VolumesConfig:
    # volume scale factors V/V_DFT; either an explicit list or min/max/step
    scales: list | None = None
    min: float = 0.95
    max: float = 1.09
    step: float = 0.01

    def scale_list(self) -> list[float]:
        if self.scales:
            return [float(s) for s in self.scales]
        # never beyond max (step 0.03 from 0.95 to 1.09 stops at 1.07, not 1.10)
        n = int(np.floor((self.max - self.min) / self.step + 1e-9)) + 1
        return [round(self.min + i * self.step, 6) for i in range(n)]


@dataclass
class PhononsConfig:
    supercell_matrix: list = field(default_factory=lambda: [1, 1, 1])
    displacement: float = 0.0106      # Angstrom (0.02 bohr, as in the example)
    symprec: float = 1e-5
    symmetrize_fc: bool = True
    mesh: list = field(default_factory=lambda: [1, 1, 1])
    t_min: float = 0.0
    t_max: float = 2000.0
    t_step: float = 62.5
    cutoff_frequency: float = 1.0     # THz; modes below are excluded from F_vib
    acoustic_tolerance: float = 0.5   # THz; |nu| of the 3 Gamma acoustic modes
    imaginary_tolerance: float = 0.1  # THz; nu < -tol counts as imaginary
    fail_on_imaginary: bool = True


@dataclass
class QHAConfig:
    eos: str = "birch_murnaghan"
    t_max: float = 1000.0
    pressures: list = field(default_factory=lambda: [0.0])   # GPa
    edge_margin: float = 0.1          # V(T) must stay this fraction inside the grid
    thin_number: int = 3


@dataclass
class TemperaturesConfig:
    values: list = field(default_factory=lambda: [0.0])      # K


@dataclass
class EnsembleConfig:
    backend: str = "native"           # 'native' or 'sscha'
    n_configs: int = 100
    n_ensembles: int = 1
    antithetic: bool = True           # +u/-u pairs (variance reduction)
    classical: bool = False
    seed: int | None = 1234
    imaginary: str = "error"          # 'error' or 'abs' (use |omega|)
    n_translations: int = 3           # zero modes removed from the sampling
    # backend 'sscha' only: name in `environments` where python-sscha and
    # cellconstructor are installed (None = import them in qhaflow's python)
    sscha_environment: str | None = None


@dataclass
class ObservableConfig:
    name: str = "energy"
    # shell commands executed in each configuration folder after pw.x
    commands: list = field(default_factory=list)
    # 'energy' | 'pyzfs[:relative/path/zfs.xml]' | 'loadtxt:file' |
    # 'python:module:function'  (function(path: Path) -> array-like)
    parser: str = "energy"
    keep_outdir: bool = False         # keep ./tmp (e.g. wavefunctions) after the task
    # name in `environments` activated (in a subshell) before `commands`
    environment: str | None = None
    tensor_3x3: bool = False          # also report D, E from a 3x3 tensor
    n_bootstrap: int = 1000           # bootstrap resamples for the errors on D, E (0 = off)
    bootstrap_seed: int | None = 0    # None = not reproducible


@dataclass
class SlurmProfile:
    directives: dict = field(default_factory=dict)   # sbatch --key=value
    environment: str | None = None                   # name in `environments`, run before setup
    setup: str = ""                                  # module loads, env activation


@dataclass
class SlurmConfig:
    executor: str = "slurm"           # 'slurm' or 'local' (sequential, for tests)
    max_array_size: int = 1000
    max_concurrent: int = 0           # %N throttle (0 = no throttle)
    max_retries: int = 2
    driver_command: str = "qhaflow"   # how the driver job calls this package
    profiles: dict = field(default_factory=lambda: {
        "dft": SlurmProfile(), "driver": SlurmProfile()})
    stage_profiles: dict = field(default_factory=dict)


@dataclass
class RelaxSettings:
    """Relaxations with an ASE calculator (QE uses its own namelist thresholds)."""
    fmax: float = 1e-3                # eV/A (vc-relax: also the stress criterion, ASE filter units)
    max_steps: int = 2000             # per job; an unconverged relax restarts from relax.traj
    optimizer: str = "BFGS"           # any ase.optimize class: BFGS, LBFGS, FIRE, ...
    pressure_GPa: float = 0.0         # target pressure of the vc-relax


@dataclass
class CalculatorConfig:
    type: str = "qe"                  # 'qe' or 'ase'
    # type 'ase': preset (upet, pet-mad, mace-mp, mace, sevennet, orb, emt) or 'pkg.module:callable'
    model: str | None = None
    kwargs: dict = field(default_factory=dict)        # passed to the model's calculator
    environment: str | None = None    # name in `environments` (Python env with the model)
    profile: str | None = None        # SLURM profile of its jobs (default: 'dft')
    tasks_per_job: int = 0            # tasks per array element (0 = all in one job)
    inline: bool = False              # run in the qhaflow process (driver job) instead of sbatch
    relax: RelaxSettings = field(default_factory=RelaxSettings)


@dataclass
class Config:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    qe: QEConfig = field(default_factory=QEConfig)
    vc_relax: VcRelaxConfig = field(default_factory=VcRelaxConfig)
    volumes: VolumesConfig = field(default_factory=VolumesConfig)
    phonons: PhononsConfig = field(default_factory=PhononsConfig)
    qha: QHAConfig = field(default_factory=QHAConfig)
    temperatures: TemperaturesConfig = field(default_factory=TemperaturesConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    observable: ObservableConfig = field(default_factory=ObservableConfig)
    slurm: SlurmConfig = field(default_factory=SlurmConfig)
    # named shell snippets (conda activate, module load, ...) referenced by
    # ensemble.sscha_environment, observable.environment, slurm profiles
    environments: dict = field(default_factory=dict)
    # named calculators; 'qe' always exists (the pw.x setup of the `qe` section)
    calculators: dict = field(default_factory=dict)
    # stage name (or 'default') -> calculator name
    stage_calculators: dict = field(default_factory=dict)

    root: Path = field(default=Path("."), repr=False)
    path: Path | None = field(default=None, repr=False)

    # ---- derived helpers ------------------------------------------------ #
    def calculator_name(self, stage: str) -> str:
        return self.stage_calculators.get(stage, self.stage_calculators.get("default", "qe"))

    def calculator_for(self, stage: str) -> "CalculatorConfig":
        name = self.calculator_name(stage)
        if name not in self.calculators:
            raise KeyError(f"calculator '{name}' (stage {stage}) not defined in 'calculators'")
        return self.calculators[name]

    def profile_for(self, stage: str) -> SlurmProfile:
        default = self.calculator_for(stage).profile or "dft"
        name = self.slurm.stage_profiles.get(stage, default)
        if name not in self.slurm.profiles:
            raise KeyError(f"SLURM profile '{name}' (stage {stage}) not defined")
        return self.slurm.profiles[name]

    def environment(self, name: str | None) -> str:
        """Shell lines of a named environment ('' for None)."""
        if not name:
            return ""
        if name not in self.environments:
            raise KeyError(f"environment '{name}' not defined in 'environments' "
                           f"(defined: {sorted(self.environments)})")
        return str(self.environments[name]).rstrip()

    def qe_overrides(self, stage: str) -> dict:
        out: dict = {}
        for key in ("all", stage):
            for nl, kv in (self.qe.overrides.get(key) or {}).items():
                out.setdefault(nl, {}).update(kv or {})
        return out

    def supercell_matrix(self) -> np.ndarray:
        m = np.array(self.phonons.supercell_matrix, dtype=int)
        return np.diag(m) if m.ndim == 1 else m


def _build(cls, data: Any, where: str):
    if not dataclasses.is_dataclass(cls):
        return data
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise TypeError(f"{where}: expected a mapping")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls) if f.init}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"unknown key(s) in '{where}': {sorted(unknown)}")
    kwargs = {}
    for k, v in data.items():
        t = hints[k]
        if dataclasses.is_dataclass(t):
            kwargs[k] = _build(t, v, f"{where}.{k}")
        else:
            kwargs[k] = v
    return cls(**kwargs)


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text()) or {}
    profiles = (data.get("slurm") or {}).pop("profiles", None)
    calculators = data.pop("calculators", None) or {}
    cfg = _build(Config, data, "config")
    cfg.calculators = {"qe": CalculatorConfig(type="qe")}
    for k, v in calculators.items():
        c = _build(CalculatorConfig, v, f"calculators.{k}")
        if c.type not in ("qe", "ase"):
            raise ValueError(f"calculators.{k}.type must be 'qe' or 'ase'")
        if c.type == "ase" and not c.model:
            raise ValueError(f"calculators.{k}: type 'ase' needs 'model' "
                             "(e.g. upet, mace-mp, or 'package.module:callable')")
        cfg.calculators[k] = c
    if profiles is not None:
        cfg.slurm.profiles = {k: _build(SlurmProfile, v, f"slurm.profiles.{k}")
                              for k, v in profiles.items()}
    cfg.root = path.parent
    cfg.path = path
    if cfg.ensemble.antithetic and cfg.ensemble.n_configs % 2:
        raise ValueError("ensemble.n_configs must be even when antithetic = true")
    if cfg.ensemble.backend not in ("native", "sscha"):
        raise ValueError("ensemble.backend must be 'native' or 'sscha'")
    for pat in cfg.qe.keep_in_outdir:
        if Path(str(pat)).is_absolute() or ".." in Path(str(pat)).parts:
            raise ValueError(f"qe.keep_in_outdir: '{pat}' must be relative to outdir, without '..'")
    refs = [("ensemble.sscha_environment", cfg.ensemble.sscha_environment),
            ("observable.environment", cfg.observable.environment)]
    refs += [(f"slurm.profiles.{k}.environment", v.environment) for k, v in cfg.slurm.profiles.items()]
    refs += [(f"calculators.{k}.environment", v.environment) for k, v in cfg.calculators.items()]
    from .stages import STAGE_NAMES          # late import: stages imports config
    for st, name in cfg.stage_calculators.items():
        if st != "default" and st not in STAGE_NAMES:
            raise KeyError(f"stage_calculators: unknown stage '{st}' (stages: {', '.join(STAGE_NAMES)})")
        if name not in cfg.calculators:
            raise KeyError(f"stage_calculators.{st} = '{name}' is not defined in 'calculators'")
    for k, v in cfg.calculators.items():
        if v.profile and v.profile not in cfg.slurm.profiles:
            raise KeyError(f"calculators.{k}.profile = '{v.profile}' is not a SLURM profile")
    if cfg.calculator_for("ensemble").type == "ase" and cfg.observable.commands:
        raise ValueError("observable.commands are run after pw.x: they are not available when "
                         "the ensemble stage uses an ASE calculator (use parser 'energy' or "
                         "'python:module:function' on result.extxyz)")
    for where, name in refs:
        if name and name not in cfg.environments:
            raise KeyError(f"{where} = '{name}' is not defined in 'environments' "
                           f"(defined: {sorted(cfg.environments)})")
    if cfg.slurm.executor not in ("slurm", "local"):
        raise ValueError("slurm.executor must be 'slurm' or 'local'")
    return cfg
