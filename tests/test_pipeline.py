"""End-to-end test of the whole workflow with a mock pw.x (ASE EMT, fcc Cu),
both with the local executor and with fake sbatch/squeue commands."""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

HERE = Path(__file__).resolve().parent
MOCK = HERE / "mock_pw.py"

PW_IN = """&CONTROL
  calculation = 'scf'
  prefix = 'cu'
  pseudo_dir = './pseudo'
  forc_conv_thr = 1.0d-5
/
&SYSTEM
  ibrav = 2, celldm(1) = 6.80, nat = 4, ntyp = 2
  ecutwfc = 40.0, occupations = 'smearing', degauss = 0.02
  nspin = 1.0
/
&ELECTRONS
  conv_thr = 1d-10
/
ATOMIC_SPECIES
Cu1  63.546  Cu.pbe.UPF
Cu2  63.546  Cu.pbe.UPF
K_POINTS automatic
4 4 4 0 0 0
CELL_PARAMETERS angstrom
3.65 0.0 0.0
0.0 3.65 0.0
0.0 0.0 3.65
ATOMIC_POSITIONS crystal
Cu1 0.0 0.0 0.0
Cu2 0.0 0.5 0.5
Cu1 0.5 0.0 0.5
Cu2 0.5 0.5 0.0
"""


def _merge(a: dict, b: dict) -> dict:
    for k, v in b.items():
        a[k] = _merge(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a


def make_project(root: Path, executor="local", extra: dict | None = None, **slurm_extra) -> Path:
    (root / "00_input").mkdir(parents=True)
    # ibrav=2/celldm in the template must be dropped in favour of CELL_PARAMETERS
    (root / "00_input" / "pw.in").write_text(PW_IN.replace("ibrav = 2, celldm(1) = 6.80, ", "ibrav = 0, "))
    cfg = {
        "qe": {"command": f"{sys.executable} {MOCK} -in pw.in > pw.out",
               "kpoints": {"volumes_phonons": "gamma"}},
        "volumes": {"min": 0.94, "max": 1.06, "step": 0.02},
        "phonons": {"supercell_matrix": [2, 2, 2], "displacement": 0.01, "mesh": [8, 8, 8],
                    "t_max": 1000, "t_step": 50},
        "qha": {"t_max": 800, "pressures": [0.0, 1.0]},
        "temperatures": {"values": [0.0, 300.0]},
        "ensemble": {"n_configs": 20, "n_ensembles": 2},
        "observable": {"name": "etot", "parser": "loadtxt:obs.dat",
                       "commands": ["grep '^!' pw.out | tail -1 | awk '{print $5}' > obs.dat"]},
        "slurm": {"executor": executor, "max_retries": 1,
                  "driver_command": f"{sys.executable} -m qhaflow.cli",
                  "profiles": {"dft": {"directives": {"time": "00:10:00"}, "setup": "echo setup"},
                               "driver": {"directives": {}, "setup": ""}},
                  **slurm_extra},
    }
    _merge(cfg, extra or {})
    (root / "qhaflow.yaml").write_text(yaml.safe_dump(cfg))
    return root / "qhaflow.yaml"


def check_results(root: Path):
    sp = json.loads((root / "02_volumes" / "state_points.json").read_text())
    assert len(sp) == 4
    v = {p["name"]: p["volume"] for p in sp}
    assert v["T_300_P_0"] > v["T_0_P_0"]          # thermal expansion
    assert v["T_0_P_1"] < v["T_0_P_0"]            # compression
    summ = json.loads((root / "03_temperatures" / "observable_etot_summary.json").read_text())
    res = {r["state_point"]: r["all"] for r in summ["results"]}
    assert res["T_300_P_0"]["n_configs"] == 40
    # mean potential energy above the equilibrium one, larger at 300 K
    e0 = {}
    for name in res:
        out = root / "03_temperatures" / name / "Relax" / "pw.out"
        txt = [l for l in out.read_text().splitlines() if l.startswith("!")]
        e0[name] = float(txt[-1].split()[4])
    d0 = res["T_0_P_0"]["mean"] - e0["T_0_P_0"]
    d300 = res["T_300_P_0"]["mean"] - e0["T_300_P_0"]
    assert 0 < d0 < d300


def test_local_pipeline(tmp_path, monkeypatch):
    from qhaflow.config import load_config
    from qhaflow.engine import Engine

    monkeypatch.setenv("MOCK_FAIL_PATTERN", "vol_1.00/Phonons/disp-000")
    cfg = load_config(make_project(tmp_path))
    eng = Engine(cfg, verbose=False)
    assert eng.run() == "finished"
    check_results(tmp_path)
    # the simulated crash was retried
    assert (tmp_path / "02_volumes/vol_1.00/Phonons/disp-000/pw.out.1").exists()
    # pw.in hygiene: no ibrav/celldm leftovers, integer nspin, absolute pseudo_dir
    txt = (tmp_path / "02_volumes/vol_1.00/Relax/pw.in").read_text()
    assert "celldm" not in txt and "nspin = 1\n" in txt and str(tmp_path) in txt
    assert "Cu2" in (tmp_path / "02_volumes/vol_1.00/Phonons/disp-000/pw.in").read_text()


def _fake_slurm(bindir: Path):
    """sbatch runs the script synchronously (array indices in sequence);
    squeue reports an empty queue."""
    bindir.mkdir()
    sbatch = bindir / "sbatch"
    sbatch.write_text(f"""#!{sys.executable}
import os, re, subprocess, sys
args = sys.argv[1:]
script = args[-1]
cnt = os.path.join(os.path.dirname(script), ".jobcount")
n = int(open(cnt).read()) + 1 if os.path.exists(cnt) else 1000
open(cnt, "w").write(str(n))
text = open(script).read()
m = re.search(r"--array=0-(\\d+)", text)
env = dict(os.environ, SLURM_JOB_ID=str(n), SLURM_ARRAY_JOB_ID=str(n))
if m:
    for i in range(int(m.group(1)) + 1):
        subprocess.run(["bash", script], env=dict(env, SLURM_ARRAY_TASK_ID=str(i)),
                       stdout=subprocess.DEVNULL)
    print(n)
else:
    # driver job: queued, executed later by the test (afterany semantics)
    with open(os.path.join(os.path.dirname(script), ".queue"), "a") as q:
        q.write(f"{{n}} {{script}}\\n")
    print(n)
""")
    squeue = bindir / "squeue"
    squeue.write_text("#!/bin/bash\nexit 0\n")
    for f in (sbatch, squeue):
        f.chmod(f.stat().st_mode | stat.S_IEXEC)


def test_slurm_pipeline(tmp_path):
    bindir = tmp_path / "bin"
    _fake_slurm(bindir)
    proj = tmp_path / "proj"
    cfgfile = make_project(proj, executor="slurm", max_array_size=7, max_concurrent=3)
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}",
               PYTHONPATH=str(HERE.parent / "src"))
    res = subprocess.run([sys.executable, "-m", "qhaflow.cli", "-c", str(cfgfile), "run"],
                         cwd=proj, env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    queue = proj / ".qhaflow" / "scripts" / ".queue"
    n_drivers = 0
    while queue.exists() and queue.read_text().strip():
        lines = queue.read_text().strip().splitlines()
        queue.write_text("\n".join(lines[1:]) + ("\n" if lines[1:] else ""))
        job, script = lines[0].split()
        r = subprocess.run(["bash", script], env=dict(env, SLURM_JOB_ID=job),
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        n_drivers += 1
    assert n_drivers >= 6
    check_results(proj)
    scripts = sorted((proj / ".qhaflow" / "scripts").glob("ensemble_s1_c*.sh"))
    assert len(scripts) > 1                        # arrays split by max_array_size
    assert "#SBATCH --array=0-6%3" in scripts[0].read_text()
    st = subprocess.run([sys.executable, "-m", "qhaflow.cli", "-c", str(cfgfile), "status"],
                        cwd=proj, env=env, capture_output=True, text=True)
    assert "collected" in st.stdout


def test_ensemble_statistics():
    """Native sampler vs phonopy's analytic thermal displacements."""
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from qhaflow.ensemble import sample_displacements
    from ase.build import bulk
    from ase.calculators.emt import EMT

    a = bulk("Cu", cubic=True)
    u = PhonopyAtoms(symbols=a.get_chemical_symbols(), cell=a.cell[:],
                     scaled_positions=a.get_scaled_positions(), masses=a.get_masses())
    ph = Phonopy(u, supercell_matrix=np.diag([2, 2, 2]), primitive_matrix="P")
    ph.generate_displacements(distance=0.01)
    forces = []
    for sc in ph.supercells_with_displacements:
        from ase import Atoms
        at = Atoms(sc.symbols, cell=sc.cell, scaled_positions=sc.scaled_positions, pbc=True)
        at.calc = EMT()
        forces.append(at.get_forces())
    ph.forces = forces
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    fc = ph.force_constants
    masses = np.asarray(ph.supercell.masses)
    for T in (0.0, 300.0):
        disp, info = sample_displacements(fc, masses, T, 20000, np.random.default_rng(1))
        sample = (disp**2).sum(axis=2).mean()
        analytic = np.mean(info["msd_analytic_A2"])
        assert abs(sample / analytic - 1) < 0.03
        # phonopy reference: supercell modes = phonons of the unit cell on a 2x2x2 mesh
        ph.run_mesh([2, 2, 2], is_gamma_center=True, with_eigenvectors=True, is_mesh_symmetry=False)
        ph.run_thermal_displacements(temperatures=[T], freq_min=1e-3)
        td = np.asarray(ph.thermal_displacements.thermal_displacements)[0]
        ref = td.reshape(-1, 3).sum(axis=1).mean()
        # phonopy includes the acoustic Gamma modes as excluded (freq_min), same as us
        assert abs(analytic / ref - 1) < 0.02, (analytic, ref)


def test_parse_example_inputs():
    """Reading the NV-diamond inputs of the original example (if available)."""
    ex = Path("/home/claude/QHA_Example")
    if not ex.exists():
        pytest.skip("example folder not available")
    from qhaflow.qe import parse_pw_input, read_structure
    t = parse_pw_input(ex / "00_input/pw.in")
    assert t.get("SYSTEM", "nspin") == "2"
    a = read_structure(ex / "00_input/pw.in", t)
    assert len(a) == 511


def test_failed_sbatch_does_not_consume_retries(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in (("sbatch", "echo 'sbatch: error: invalid account or expired budget' >&2; exit 1"),
                       ("squeue", "exit 0"), ("scancel", "exit 0")):
        f = bindir / name
        f.write_text(f"#!/bin/bash\n{body}\n")
        f.chmod(0o755)
    proj = tmp_path / "proj"
    cfgfile = make_project(proj, executor="slurm")
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", PYTHONPATH=str(HERE.parent / "src"))
    for _ in range(4):   # more than max_retries + 1
        r = subprocess.run([sys.executable, "-m", "qhaflow.cli", "-c", str(cfgfile), "run"],
                           cwd=proj, env=env, capture_output=True, text=True)
        assert r.returncode == 1 and "SUBMISSION FAILED" in r.stdout, r.stdout + r.stderr
    state = json.loads((proj / ".qhaflow" / "state.json").read_text())
    rec = state["stages"]["vc_relax"]
    assert rec["status"] == "prepared" and rec["attempts"] == {}


def test_start_from_legacy_results(tmp_path):
    """Volumes + QHA done elsewhere (old scripts): only relaxed.out files,
    eos_vol.dat and thermal_properties.yaml on disk, no qhaflow state."""
    import shutil
    from qhaflow.config import load_config
    from qhaflow.engine import Engine
    from qhaflow.qe.pwinput import write_pw_input
    from qhaflow.stages import Context
    from qhaflow.structures import load_atoms

    cfgfile = make_project(tmp_path)
    assert Engine(load_config(cfgfile), verbose=False).run(until="volumes_phonons") == "finished"
    ctx = Context.from_config(load_config(cfgfile))
    # turn the project into an "old-style" one
    shutil.rmtree(tmp_path / ".qhaflow")
    shutil.rmtree(tmp_path / "01_relax")
    for _, vdir in ctx.volume_dirs():
        r = vdir / "Relax"
        write_pw_input(r / "relaxed.out", ctx.template, load_atoms(r / "relaxed.json"), "relax")
        for f in ("relaxed.json", "start.json", "pw.out", ".qhaflow_done"):
            (r / f).unlink()
        for f in (vdir / "Phonons").iterdir():
            if f.name != "thermal_properties.yaml":
                shutil.rmtree(f) if f.is_dir() else f.unlink()

    eng = Engine(load_config(cfgfile), verbose=False)
    assert eng.run(from_stage="temperatures_relax") == "finished"
    st = eng.state.data["stages"]
    assert st["vc_relax"]["status"] == st["qha"]["status"] == "skipped"
    check_results(tmp_path)


def test_start_from_missing_inputs(tmp_path):
    from qhaflow.config import load_config
    from qhaflow.engine import Engine
    make_project(tmp_path)
    eng = Engine(load_config(tmp_path / "qhaflow.yaml"), verbose=False)
    assert eng.run(from_stage="temperatures_relax") == "failed"
    assert "temperatures_relax" not in eng.state.data["stages"] or \
        eng.state.data["stages"]["temperatures_relax"]["status"] == "pending"


def test_failed_sbatch_does_not_consume_retries(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    sb = bindir / "sbatch"
    sb.write_text("#!/bin/bash\necho 'sbatch: error: invalid account or expired budget' >&2\nexit 1\n")
    sq = bindir / "squeue"
    sq.write_text("#!/bin/bash\nexit 0\n")
    for f in (sb, sq):
        f.chmod(0o755)
    proj = tmp_path / "proj"
    cfgfile = make_project(proj, executor="slurm")
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}",
               PYTHONPATH=str(HERE.parent / "src"))
    for _ in range(4):
        r = subprocess.run([sys.executable, "-m", "qhaflow.cli", "-c", str(cfgfile), "run"],
                           cwd=proj, env=env, capture_output=True, text=True)
        assert r.returncode == 1 and "SUBMISSION FAILED" in r.stdout, r.stdout + r.stderr
    state = json.loads((proj / ".qhaflow" / "state.json").read_text())
    assert state["stages"]["vc_relax"]["status"] == "prepared"
    assert state["stages"]["vc_relax"]["attempts"].get("01_relax", 0) == 0


def test_start_from_ensemble_with_legacy_temperature_folder(tmp_path):
    """Old-style 03_temperatures/T_0.0 (relaxed.out + Phonons/pw.in +
    FORCE_CONSTANTS in Ry/bohr^2) adopted by `run --from ensemble`."""
    import shutil
    from phonopy.file_IO import write_FORCE_CONSTANTS
    from qhaflow.config import load_config
    from qhaflow.constants import BOHR_ANG, RY_EV
    from qhaflow.engine import Engine
    from qhaflow.qe.pwinput import write_pw_input
    from qhaflow.stages import Context
    from qhaflow.structures import load_atoms

    cfgfile = make_project(tmp_path)
    assert Engine(load_config(cfgfile), verbose=False).run() == "finished"
    summ = tmp_path / "03_temperatures" / "observable_etot_summary.json"
    ref = {r["state_point"]: r["all"] for r in json.loads(summ.read_text())["results"]}
    info0 = json.loads((tmp_path / "03_temperatures/T_0_P_0/Ensemble/ensemble_1/ensemble_info.json").read_text())

    ctx = Context.from_config(load_config(cfgfile))
    new = tmp_path / "03_temperatures" / "T_0_P_0"
    old = tmp_path / "03_temperatures" / "T_0.0"
    (old / "Relax").mkdir(parents=True)
    (old / "Phonons").mkdir()
    relaxed = load_atoms(new / "Relax" / "relaxed.json")
    write_pw_input(old / "Relax" / "relaxed.out", ctx.template, relaxed, "relax")
    write_pw_input(old / "Phonons" / "pw.in", ctx.template, load_atoms(new / "Phonons" / "unitcell.json"), "scf")
    fc = np.load(new / "Phonons" / "force_constants.npy")
    write_FORCE_CONSTANTS(fc * BOHR_ANG**2 / RY_EV, filename=str(old / "Phonons" / "FORCE_CONSTANTS"))
    shutil.rmtree(new)
    shutil.rmtree(tmp_path / ".qhaflow")
    summ.unlink()

    eng = Engine(load_config(cfgfile), verbose=False)
    assert eng.run(from_stage="ensemble") == "finished"
    assert np.allclose(np.load(new / "Phonons" / "force_constants.npy"), fc, atol=1e-8)
    got = {r["state_point"]: r["all"] for r in json.loads(summ.read_text())["results"]}
    # same distribution (degenerate eigenvectors may rotate, so not bit-identical)
    info1 = json.loads((new / "Ensemble/ensemble_1/ensemble_info.json").read_text())
    assert np.allclose(info1["msd_analytic_A2"], info0["msd_analytic_A2"], rtol=1e-8)
    a, b = got["T_0_P_0"], ref["T_0_P_0"]
    assert abs(a["mean"] - b["mean"]) < 4 * np.hypot(a["stderr"], b["stderr"])
    assert got["T_300_P_0"]["mean"] == ref["T_300_P_0"]["mean"]   # untouched state point


def test_adopt_legacy_forces_in_bohr(tmp_path):
    """Force constants rebuilt from supercell-*/nv-forces.out (Ry/bohr) and a
    phonopy_disp.yaml written with phonopy's QE interface (bohr)."""
    from ase import Atoms
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from qhaflow.config import load_config
    from qhaflow.constants import BOHR_ANG, RY_EV
    from qhaflow.phonons import adopt_legacy, build_phonopy
    from qhaflow.qe.pwinput import parse_pw_input, write_pw_input
    from qhaflow.qe.pwinput import read_structure_with_template

    cfgfile = make_project(tmp_path / "p")
    cfg = load_config(cfgfile)
    tpl = parse_pw_input(tmp_path / "p" / "00_input" / "pw.in")
    a = bulk("Cu", cubic=True, a=3.62)
    a.set_array("qe_labels", np.array(["Cu1", "Cu2", "Cu1", "Cu2"], dtype="<U16"))
    a.set_array("qe_ifpos", np.ones((4, 3), int))
    a.set_masses([63.546] * 4)
    old = tmp_path / "T_0.0" / "Phonons"
    old.mkdir(parents=True)
    write_pw_input(old / "pw.in", tpl, a, "scf")
    # the old scripts: phonopy QE interface, bohr units, distance 0.02 bohr
    ub = PhonopyAtoms(symbols=["Cu"] * 4, cell=a.cell[:] / BOHR_ANG,
                      scaled_positions=a.get_scaled_positions(), masses=[63.546] * 4)
    ph_old = Phonopy(ub, supercell_matrix=np.diag([2, 2, 2]), primitive_matrix="P", calculator="qe")
    ph_old.generate_displacements(distance=0.02)
    ph_old.save(old / "phonopy_disp.yaml")
    for i, sc in enumerate(ph_old.supercells_with_displacements):
        d = old / f"supercell-{i:03d}"
        d.mkdir()
        at = Atoms(sc.symbols, cell=np.asarray(sc.cell) * BOHR_ANG,
                   scaled_positions=sc.scaled_positions, pbc=True)
        at.calc = EMT()
        f = at.get_forces() * BOHR_ANG / RY_EV
        lines = ["#     Forces acting on atoms (Ry/Bohr)"]
        lines += [f"     atom {k + 1:5d}   force = {x:12.8f} {y:12.8f} {z:12.8f}" for k, (x, y, z) in enumerate(f)]
        (d / "nv-forces.out").write_text("\n".join(lines) + "\n")
    pdir = tmp_path / "new" / "Phonons"
    note = adopt_legacy(old, pdir, tpl, cfg, write_dynmat=True)
    assert "force sets" in note and (pdir / "dynmat_gamma_from_phonopy.dat").is_file()
    # reference: same calculation directly in Angstrom / eV
    atoms = read_structure_with_template(old / "pw.in", tpl)
    ph = build_phonopy(atoms, cfg)
    ph.generate_displacements(distance=0.02 * BOHR_ANG)
    forces = []
    for sc in ph.supercells_with_displacements:
        at = Atoms(sc.symbols, cell=sc.cell, scaled_positions=sc.scaled_positions, pbc=True)
        at.calc = EMT()
        forces.append(at.get_forces())
    ph.forces = forces
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    fc = np.load(pdir / "force_constants.npy")
    # tolerance set by the 8 decimals of the fake nv-forces.out over a 0.02 bohr step
    assert np.abs(fc - ph.force_constants).max() < 1e-5 * np.abs(fc).max()


FAKE_SSCHA = {
    "cellconstructor/__init__.py": "",
    "cellconstructor/Phonons.py": """
import numpy as np
class _S:
    pass
class Phonons:
    def __init__(self, prefix, nqirr=1):
        lines = open(prefix + "1").read().splitlines()
        nat = int(lines[2].split()[1])
        self.structure = _S()
        self.structure.coords = np.zeros((nat, 3))
    def Symmetrize(self): pass
    def ForcePositiveDefinite(self): pass
""",
    "sscha/__init__.py": "",
    "sscha/Ensemble.py": """
import copy, numpy as np
class Ensemble:
    def __init__(self, dyn, T):
        self.dyn = dyn
    def generate(self, n, evenodd=True):
        rng = np.random.default_rng(0)
        shape = self.dyn.structure.coords.shape
        if evenodd:     # pairs as the two halves of the ensemble
            d = 0.01 * rng.standard_normal((n // 2,) + shape)
            d = np.concatenate([d, -d])
        else:
            d = 0.01 * rng.standard_normal((n,) + shape)
        self.structures = []
        for di in d:
            s = copy.deepcopy(self.dyn.structure)
            s.coords = s.coords + di
            self.structures.append(s)
""",
}


def test_separate_environments(tmp_path):
    """sscha/cellconstructor only exist in the 'sscha' environment, the
    observable commands need the 'obs' one, and pw.x must see neither."""
    from qhaflow.config import load_config
    from qhaflow.engine import Engine

    fake = tmp_path / "fake_sscha_env"
    for rel, txt in FAKE_SSCHA.items():
        (fake / rel).parent.mkdir(parents=True, exist_ok=True)
        (fake / rel).write_text(txt)
    import importlib.util
    assert importlib.util.find_spec("sscha") is None      # not in qhaflow's python
    extra = {
        "environments": {
            "sscha": f"export PYTHONPATH={fake}:$PYTHONPATH",
            "obs": "export OBS_ENV=on",
            "drv": "echo driver-env",
        },
        "qe": {"command": f'test -z "$OBS_ENV" && {sys.executable} {MOCK} -in pw.in > pw.out'},
        "temperatures": {"values": [300.0]},
        "qha": {"pressures": [0.0]},
        "ensemble": {"backend": "sscha", "sscha_environment": "sscha", "n_configs": 6,
                     "n_ensembles": 1},
        "observable": {"environment": "obs", "commands": [
            'test "$OBS_ENV" = on', "grep '^!' pw.out | tail -1 | awk '{print $5}' > obs.dat"]},
        "slurm": {"profiles": {"driver": {"environment": "drv"}}},
    }
    cfgfile = make_project(tmp_path / "p", extra=extra)
    eng = Engine(load_config(cfgfile), verbose=False)
    assert eng.run() == "finished"
    edir = tmp_path / "p/03_temperatures/T_300_P_0/Ensemble/ensemble_1"
    assert (edir / "sscha" / "displacements_sscha.npy").is_file()
    run_sh = (edir / "conf_0001" / "run.sh").read_text()
    assert "export OBS_ENV=on" in run_sh and run_sh.index("pw.x") < run_sh.index("OBS_ENV=on") \
        if "pw.x" in run_sh else "export OBS_ENV=on" in run_sh
    summ = json.loads((tmp_path / "p/03_temperatures/observable_etot_summary.json").read_text())
    assert summ["results"][0]["all"]["n_configs"] == 6
    assert summ["results"][0]["all"]["pairing"] == "halves"     # evenodd pairs recognised
    # the driver script gets its environment
    from qhaflow import slurm
    cfg = load_config(cfgfile)
    txt = slurm.driver_script(cfg.slurm.profiles["driver"], "d", tmp_path, "qhaflow run", tmp_path,
                              env=cfg.environment(cfg.slurm.profiles["driver"].environment))
    assert "echo driver-env" in txt


def test_unknown_environment_is_rejected(tmp_path):
    from qhaflow.config import load_config
    cfgfile = make_project(tmp_path, extra={"observable": {"environment": "pyzfs"}})
    with pytest.raises(KeyError, match="pyzfs"):
        load_config(cfgfile)


def test_failed_observable_does_not_redo_scf(tmp_path):
    """If pyzfs (here a fake command) fails after a converged SCF, the retry
    repeats only the observable, as long as the outdir is still there."""
    from qhaflow.config import load_config
    from qhaflow.engine import Engine

    fail_once = ('case "$PWD" in *conf_000[12]) if [ ! -f .obs_failed ]; then touch .obs_failed; '
                 '{ case "$PWD" in *conf_0002) rm -rf tmp ;; esac; }; exit 1; fi ;; esac')
    extra = {
        "qe": {"command": f"mkdir -p tmp && {sys.executable} {MOCK} -in pw.in > pw.out && echo run >> .pw_runs"},
        "temperatures": {"values": [300.0]},
        "qha": {"pressures": [0.0]},
        "ensemble": {"n_configs": 4, "n_ensembles": 1},
        "observable": {"commands": [fail_once,
                                    "grep '^!' pw.out | tail -1 | awk '{print $5}' > obs.dat"]},
    }
    cfgfile = make_project(tmp_path, extra=extra)
    assert Engine(load_config(cfgfile), verbose=False).run() == "finished"
    edir = tmp_path / "03_temperatures/T_300_P_0/Ensemble/ensemble_1"
    runs = {c.name: len((c / ".pw_runs").read_text().split()) for c in sorted(edir.glob("conf_*"))}
    assert runs == {"conf_0001": 1, "conf_0002": 2, "conf_0003": 1, "conf_0004": 1}
    assert "pw.x skipped" in (edir / "conf_0001" / "run.log").read_text()
    assert not (edir / "conf_0001" / "pw.out.1").exists()      # SCF output kept
    assert not (edir / "conf_0001" / "tmp").exists()           # cleaned after success
    summ = json.loads((tmp_path / "03_temperatures/observable_etot_summary.json").read_text())
    assert summ["results"][0]["all"]["n_configs"] == 4


def test_keep_files_in_outdir(tmp_path):
    """scf.xml and the observable's XML survive the outdir cleanup, the
    wavefunctions (scf.save/) do not."""
    from qhaflow.config import load_config
    from qhaflow.engine import Engine

    extra = {
        "qe": {"command": (f"{sys.executable} {MOCK} -in pw.in > pw.out && mkdir -p tmp/scf.save"
                           " && touch tmp/scf.xml tmp/scf.save/wfc1.dat"),
               "keep_in_outdir": ["*.xml"]},
        "temperatures": {"values": [300.0]},
        "qha": {"pressures": [0.0]},
        "ensemble": {"n_configs": 4, "n_ensembles": 1},
        "observable": {"commands": ["grep '^!' pw.out | tail -1 | awk '{print $5}' > tmp/zfs.xml"],
                       "parser": "loadtxt:tmp/zfs.xml"},
    }
    cfgfile = make_project(tmp_path, extra=extra)
    assert Engine(load_config(cfgfile), verbose=False).run() == "finished"
    conf = tmp_path / "03_temperatures/T_300_P_0/Ensemble/ensemble_1/conf_0001"
    assert (conf / "tmp" / "scf.xml").is_file() and (conf / "tmp" / "zfs.xml").is_file()
    assert not (conf / "tmp" / "scf.save").exists()
    assert not (conf / ".qhaflow_keep").exists()
    relax = tmp_path / "02_volumes/vol_1.00/Relax"
    assert (relax / "tmp" / "scf.xml").is_file() and not (relax / "tmp" / "scf.save").exists()
    summ = json.loads((tmp_path / "03_temperatures/observable_etot_summary.json").read_text())
    assert summ["results"][0]["all"]["n_configs"] == 4


def test_keep_in_outdir_rejects_parent_paths(tmp_path):
    from qhaflow.config import load_config
    cfgfile = make_project(tmp_path, extra={"qe": {"keep_in_outdir": ["../x.xml"]}})
    with pytest.raises(ValueError, match="keep_in_outdir"):
        load_config(cfgfile)



def test_group_samples_pairings():
    from qhaflow.observables import group_samples
    rng = np.random.default_rng(0)
    u = rng.standard_normal((3, 5, 3))
    vals = np.arange(6.0)
    cons = np.stack([u, -u], axis=1).reshape(6, 5, 3)
    g, p = group_samples(vals, cons)
    assert p == "consecutive" and g.shape == (3, 2) and (g[:, 0] == [0, 2, 4]).all()
    g, p = group_samples(vals, np.concatenate([u, -u]))
    assert p == "halves" and (g[:, 1] == [3, 4, 5]).all()
    g, p = group_samples(vals, rng.standard_normal((6, 5, 3)))
    assert p == "none" and g.shape == (6, 1)
    g, p = group_samples(vals, None)
    assert p == "none"


def test_bootstrap_d_e_errors():
    """Bootstrap errors on D agree with linear error propagation when the
    fluctuations are small; pairs are resampled together."""
    from qhaflow.observables import d_e_from_tensor, mean_tensor_de
    rng = np.random.default_rng(1)
    t0 = np.diag([-1000.0, -1000.0, 2000.0]) + np.diag([10.0, -10.0, 0.0])   # D = 3000, E = 10
    m = 400
    odd = rng.standard_normal((m, 3, 3)) * 20.0
    even = rng.standard_normal((m, 3, 3)) * 5.0
    odd = 0.5 * (odd + odd.transpose(0, 2, 1))
    even = 0.5 * (even + even.transpose(0, 2, 1))
    groups = np.stack([t0 + even + odd, t0 + even - odd], axis=1)           # (m, 2, 3, 3)
    res = d_e_from_tensor(groups, n_bootstrap=2000, rng=np.random.default_rng(2))
    D, E, _, _ = mean_tensor_de(groups.mean(axis=(0, 1)))
    assert res["D"] == pytest.approx(D) and res["E"] == pytest.approx(E)
    assert abs(res["D"] - 3000) < 5 and abs(res["E"] - 10) < 5
    # linear propagation: D = 1.5 * traceless zz of the pair means
    pm = groups.mean(axis=1)
    zz = pm[:, 2, 2] - np.trace(pm, axis1=1, axis2=2) / 3
    lin = 1.5 * zz.std(ddof=1) / np.sqrt(m)
    assert res["D_err"] == pytest.approx(lin, rel=0.15)
    # the odd part cancels in pairs: resampling single configurations would be much larger
    single = d_e_from_tensor(groups.reshape(2 * m, 1, 3, 3), n_bootstrap=2000,
                             rng=np.random.default_rng(3))
    assert single["D_err"] > 2 * res["D_err"]
    assert "D_err" not in d_e_from_tensor(groups, n_bootstrap=0)


def test_tensor_observable_in_pipeline(tmp_path):
    from qhaflow.config import load_config
    from qhaflow.engine import Engine
    cmd = ("E=$(grep '^!' pw.out | tail -1 | awk '{print $5}'); "
           "awk -v e=$E 'BEGIN{printf \"%.10f 0 0\\n0 %.10f 0\\n0 0 1\\n\", e, 2*e}' > zfs.dat")
    extra = {"temperatures": {"values": [300.0]}, "qha": {"pressures": [0.0]},
             "ensemble": {"n_configs": 6, "n_ensembles": 2},
             "observable": {"name": "zfs", "commands": [cmd], "parser": "loadtxt:zfs.dat",
                            "tensor_3x3": True, "n_bootstrap": 300}}
    cfgfile = make_project(tmp_path, extra=extra)
    assert Engine(load_config(cfgfile), verbose=False).run() == "finished"
    summ = json.loads((tmp_path / "03_temperatures/observable_zfs_summary.json").read_text())
    r = summ["results"][0]
    for res in r["ensembles"] + [r["all"]]:
        de = res["D_E_of_mean_tensor"]
        assert res["pairing"] == "consecutive" and de["D_err"] > 0 and de["n_bootstrap"] == 300
    assert r["all"]["n_independent"] == 6
