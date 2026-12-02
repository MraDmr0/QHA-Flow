"""MLIP backend: ASE EMT plays the role of the machine-learned potential.

A fake model package lives in a folder reachable only through the
``mlip`` environment snippet, and counts how many times the model is loaded:
the point of the worker is one load per job, not per task.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pipeline import HERE, _fake_slurm, make_project  # noqa: E402

FACTORY = '''
import os
from pathlib import Path
from ase.calculators.emt import EMT

def make(counter=None, **kwargs):
    assert os.environ.get("QHAFLOW_MLIP_ENV") == "on", "not in the MLIP environment"
    if counter:
        with open(counter, "a") as f:
            f.write("load\\n")
    return EMT(**kwargs)
'''


def mlip_project(tmp_path, executor="local", calc_extra=None, **slurm_extra):
    pkg = tmp_path / "mlip_env"
    pkg.mkdir(parents=True)
    (pkg / "fake_model.py").write_text(FACTORY)
    counter = tmp_path / "model_loads.txt"
    calc = {"type": "ase", "model": "fake_model:make", "kwargs": {"counter": str(counter)},
            "environment": "mlip", "relax": {"fmax": 1e-4}}
    calc.update(calc_extra or {})
    extra = {
        "environments": {"mlip": f"export PYTHONPATH={pkg}:$PYTHONPATH\nexport QHAFLOW_MLIP_ENV=on"},
        "calculators": {"emt": calc},
        "stage_calculators": {"default": "emt"},
        "qe": {"command": "echo 'pw.x must not run' >&2; exit 1"},
        "observable": {"name": "etot", "commands": [], "parser": "energy"},
        "ensemble": {"n_configs": 10, "n_ensembles": 1},
    }
    cfgfile = make_project(tmp_path / "p", executor=executor, extra=extra, **slurm_extra)
    return cfgfile, counter


def loads(counter: Path) -> int:
    return len(counter.read_text().split()) if counter.is_file() else 0


def test_make_calculator():
    from ase.build import bulk
    from qhaflow.mlip import make_calculator

    a = bulk("Cu", cubic=True)
    a.calc = make_calculator("emt")
    e1 = a.get_potential_energy()
    a.calc = make_calculator("ase.calculators.emt:EMT")
    assert a.get_potential_energy() == pytest.approx(e1)
    assert a.get_stress().shape == (6,)
    with pytest.raises(ValueError, match="unknown MLIP"):
        make_calculator("not-a-model")
    with pytest.raises(ImportError, match="installed in this environment"):
        make_calculator("upet", model="pet-omat-l")      # not installed in the test env


def test_mlip_vc_relax_matches_direct_ase(tmp_path):
    """The worker's vc-relax equals a direct ASE FrechetCellFilter relax."""
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS
    from qhaflow.config import load_config
    from qhaflow.engine import Engine
    from qhaflow.structures import load_atoms

    cfgfile, counter = mlip_project(tmp_path)
    eng = Engine(load_config(cfgfile), verbose=False)
    assert eng.run(until="vc_relax") == "finished"
    v_flow = load_atoms(tmp_path / "p/01_relax/relaxed.json").get_volume()
    a = bulk("Cu", cubic=True, a=3.65)
    a.calc = EMT()
    BFGS(FrechetCellFilter(a), logfile=None).run(fmax=1e-4)
    assert v_flow == pytest.approx(a.get_volume(), rel=1e-5)
    # species labels survive (Cu1/Cu2 in the template)
    assert set(load_atoms(tmp_path / "p/01_relax/relaxed.json").arrays["qe_labels"]) == {"Cu1", "Cu2"}
    assert loads(counter) == 1
    assert not list((tmp_path / "p").rglob("pw.out"))


def test_mlip_full_pipeline_local(tmp_path):
    from qhaflow.config import load_config
    from qhaflow.engine import Engine

    cfgfile, counter = mlip_project(tmp_path)
    eng = Engine(load_config(cfgfile), verbose=False)
    assert eng.run() == "finished"
    root = tmp_path / "p"
    sp = {p["name"]: p["volume"] for p in json.loads((root / "02_volumes/state_points.json").read_text())}
    assert sp["T_300_P_0"] > sp["T_0_P_0"] and sp["T_0_P_1"] < sp["T_0_P_0"]
    summ = json.loads((root / "03_temperatures/observable_etot_summary.json").read_text())
    res = {r["state_point"]: r["all"] for r in summ["results"]}
    assert res["T_300_P_0"]["pairing"] == "consecutive"
    e0 = json.loads((root / "03_temperatures/T_300_P_0/Relax/result.json").read_text())["energy_eV"]
    assert res["T_300_P_0"]["mean"] > e0
    # one model load per stage with tasks, not one per task
    n_tasks = sum(len((root / ".qhaflow/tasks" / f"{s}.txt").read_text().split())
                  for s in ("vc_relax", "volumes_relax", "volumes_phonons", "temperatures_relax",
                            "temperatures_phonons", "ensemble"))
    assert n_tasks > 50 and loads(counter) == 6
    assert not list(root.rglob("pw.out"))


def test_mlip_matches_qe_mock(tmp_path):
    """Same physics (EMT) through the MLIP backend and through the mock pw.x:
    identical QHA volumes and force constants."""
    from qhaflow.config import load_config
    from qhaflow.engine import Engine

    cfg_m, _ = mlip_project(tmp_path / "m")
    cfg_q = make_project(tmp_path / "q", extra={"qha": {"pressures": [0.0]},
                                                "temperatures": {"values": [300.0]}})
    import yaml
    d = yaml.safe_load(cfg_m.read_text())
    d["qha"]["pressures"] = [0.0]
    d["temperatures"]["values"] = [300.0]
    cfg_m.write_text(yaml.safe_dump(d))
    for f in (cfg_m, cfg_q):
        assert Engine(load_config(f), verbose=False).run(until="temperatures_phonons") == "finished"
    vm = json.loads((cfg_m.parent / "02_volumes/state_points.json").read_text())[0]["volume"]
    vq = json.loads((cfg_q.parent / "02_volumes/state_points.json").read_text())[0]["volume"]
    assert vm == pytest.approx(vq, rel=2e-5)
    fm = np.load(cfg_m.parent / "03_temperatures/T_300_P_0/Phonons/force_constants.npy")
    fq = np.load(cfg_q.parent / "03_temperatures/T_300_P_0/Phonons/force_constants.npy")
    assert np.abs(fm - fq).max() < 1e-3 * np.abs(fq).max()


def test_mlip_relax_restart(tmp_path):
    """max_steps too small: the relax does not converge in one job and is
    resumed from relax.traj at the next attempt."""
    from qhaflow.config import load_config
    from qhaflow.engine import Engine

    cfgfile, counter = mlip_project(
        tmp_path, calc_extra={"relax": {"fmax": 1e-4, "max_steps": 2}})
    d = load_config(cfgfile)
    d.slurm.max_retries = 30
    eng = Engine(d, verbose=False)
    assert eng.run(until="vc_relax") == "finished"
    res = json.loads((tmp_path / "p/01_relax/result.json").read_text())
    assert res["converged"] and res["restarted"]
    assert loads(counter) > 1


def test_mlip_slurm_blocks(tmp_path):
    """Through sbatch: each array element is one worker on a block of tasks."""
    bindir = tmp_path / "bin"
    _fake_slurm(bindir)
    cfgfile, counter = mlip_project(tmp_path, executor="slurm",
                                    calc_extra={"tasks_per_job": 7, "profile": "gpu"},
                                    max_array_size=3)
    import yaml
    d = yaml.safe_load(cfgfile.read_text())
    d["slurm"]["profiles"]["gpu"] = {"directives": {"gres": "gpu:1"}, "setup": ""}
    d["qha"]["pressures"] = [0.0]
    d["temperatures"]["values"] = [300.0]
    d["ensemble"]["n_configs"] = 30
    cfgfile.write_text(yaml.safe_dump(d))
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}",
               PYTHONPATH=str(HERE.parent / "src"))
    proj = cfgfile.parent
    r = subprocess.run([sys.executable, "-m", "qhaflow.cli", "-c", str(cfgfile), "run"],
                       cwd=proj, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    queue = proj / ".qhaflow" / "scripts" / ".queue"
    while queue.exists() and queue.read_text().strip():
        lines = queue.read_text().strip().splitlines()
        queue.write_text("\n".join(lines[1:]) + ("\n" if lines[1:] else ""))
        job, script = lines[0].split()
        r = subprocess.run(["bash", script], env=dict(env, SLURM_JOB_ID=job),
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    assert (proj / "03_temperatures/observable_etot_summary.json").is_file()
    stages = ("vc_relax", "volumes_relax", "volumes_phonons", "temperatures_relax",
              "temperatures_phonons", "ensemble")
    n = {st: len((proj / ".qhaflow/tasks" / f"{st}.txt").read_text().split()) for st in stages}
    assert n["ensemble"] == 30
    scripts = sorted((proj / ".qhaflow/scripts").glob("ensemble_s1_c*.sh"))
    txt = scripts[0].read_text()
    assert "#SBATCH --gres=gpu:1" in txt and "COUNT=7" in txt and "QHAFLOW_MLIP_ENV" in txt
    assert "#SBATCH --array=0-2" in txt                   # max_array_size = 3 elements
    assert len(scripts) == 2                              # 30 tasks = 5 blocks of 7 -> 3 + 2
    # exactly one model load per block of 7 tasks, never one per task
    assert loads(counter) == sum(-(-k // 7) for k in n.values())
    assert loads(counter) < sum(n.values()) / 3
