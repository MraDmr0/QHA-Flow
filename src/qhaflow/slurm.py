"""SLURM: rendering of array/driver scripts, submission, queue queries."""

from __future__ import annotations

import getpass
import os
import shlex
import subprocess
from pathlib import Path

from .config import SlurmProfile


def _directives(profile: SlurmProfile, job_name: str, output: str, extra: dict | None = None) -> list[str]:
    d = {"job-name": job_name, "output": output}
    d.update(profile.directives or {})
    d.update(extra or {})
    lines = []
    for k, v in d.items():
        if v is None or v is False:
            continue
        lines.append(f"#SBATCH --{k}" if v is True else f"#SBATCH --{k}={v}")
    return lines


def _setup(profile: SlurmProfile, env: str) -> str:
    return "\n".join(x for x in (env.rstrip(), profile.setup.rstrip()) if x)


QE_RUNNER = """\
sed -n "$((START + 1)),$((START + COUNT))p" "$MANIFEST" | while IFS= read -r DIR; do
    if [ ! -d "$DIR" ]; then echo "qhaflow: missing task directory $DIR" >&2; continue; fi
    echo "qhaflow task: $DIR  (job $SLURM_ARRAY_JOB_ID, index $SLURM_ARRAY_TASK_ID, host $(hostname))"
    (cd "$DIR" && bash run.sh >> run.log 2>&1 < /dev/null) || echo "qhaflow: task failed: $DIR" >&2
done
"""


def mlip_runner(worker: Path, spec: Path, env: str, python: str) -> str:
    """Array body for an ASE calculator: one worker process (one model load)
    for the whole block of tasks of this array element."""
    act = f"set +e\n{env.rstrip()}\nset -e\n" if env.strip() else ""
    return (f"{act}{python} {shlex.quote(str(worker))} --spec {shlex.quote(str(spec))} "
            f'--manifest "$MANIFEST" --start "$START" --count "$COUNT"\n')


def array_script(profile: SlurmProfile, job_name: str, manifest: Path, n_elements: int,
                 max_concurrent: int, log_dir: Path, env: str = "", per_element: int = 1,
                 runner: str = QE_RUNNER) -> str:
    """Job array over a manifest; element i handles lines [i*k, (i+1)*k)."""
    arr = f"0-{n_elements - 1}" + (f"%{max_concurrent}" if max_concurrent else "")
    head = _directives(profile, job_name, str(log_dir / f"{job_name}-%A_%a.out"), {"array": arr})
    body = f"""
{_setup(profile, env)}

MANIFEST={shlex.quote(str(manifest))}
COUNT={int(per_element)}
START=$((SLURM_ARRAY_TASK_ID * COUNT))
{runner}"""
    return "#!/bin/bash\n" + "\n".join(head) + "\n" + body


def driver_script(profile: SlurmProfile, job_name: str, root: Path, command: str, log_dir: Path,
                  env: str = "") -> str:
    head = _directives(profile, job_name, str(log_dir / f"{job_name}-%j.out"))
    body = f"""
{_setup(profile, env)}

cd {shlex.quote(str(root))}
{command}
"""
    return "#!/bin/bash\n" + "\n".join(head) + "\n" + body


def submit(script: Path, dependency: list[str] | None = None, dep_type: str = "afterany") -> str:
    cmd = ["sbatch", "--parsable"]
    if dependency:
        cmd.append(f"--dependency={dep_type}:" + ":".join(dependency))
    cmd.append(str(script))
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=script.parent)
    if res.returncode != 0:
        raise RuntimeError(f"sbatch failed: {res.stderr.strip() or res.stdout.strip()}")
    return res.stdout.strip().split(";")[0].split()[-1]


def active_jobs(job_ids) -> set[str]:
    """Subset of ``job_ids`` that is still pending/running (array jobs included)."""
    job_ids = {str(j) for j in job_ids}
    if not job_ids:
        return set()
    res = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-o", "%F %i"],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"squeue failed: {res.stderr.strip()}")
    seen = set()
    for line in res.stdout.split():
        seen.add(line.split("_")[0])
    own = os.environ.get("SLURM_JOB_ID")
    return {j for j in job_ids if j in seen and j != own}


def cancel(job_ids) -> None:
    subprocess.run(["scancel", *[str(j) for j in job_ids]], capture_output=True, text=True)
