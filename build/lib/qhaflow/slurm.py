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


def array_script(profile: SlurmProfile, job_name: str, manifest: Path, n_tasks: int,
                 max_concurrent: int, log_dir: Path, env: str = "") -> str:
    arr = f"0-{n_tasks - 1}" + (f"%{max_concurrent}" if max_concurrent else "")
    head = _directives(profile, job_name, str(log_dir / f"{job_name}-%A_%a.out"), {"array": arr})
    body = f"""
{_setup(profile, env)}

MANIFEST={shlex.quote(str(manifest))}
DIR=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
if [ -z "$DIR" ] || [ ! -d "$DIR" ]; then
    echo "qhaflow: no task directory for array index $SLURM_ARRAY_TASK_ID" >&2
    exit 1
fi
echo "qhaflow task: $DIR  (job $SLURM_ARRAY_JOB_ID, index $SLURM_ARRAY_TASK_ID, host $(hostname))"
cd "$DIR"
bash run.sh >> run.log 2>&1
"""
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
