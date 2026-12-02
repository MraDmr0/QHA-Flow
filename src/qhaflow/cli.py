"""qhaflow command line.

    qhaflow init [DIR]                 write a template qhaflow.yaml (+ 00_input/)
    qhaflow run [--until STAGE]        advance the workflow (submits to SLURM)
    qhaflow run --dry-run              prepare inputs and sbatch scripts, submit nothing
    qhaflow run --retry-failed         retry a failed stage after fixing the cause
    qhaflow run --from STAGE           start from STAGE using results already on disk
    qhaflow status                     per-stage progress
    qhaflow prepare STAGE              (re)generate the inputs of one stage
    qhaflow collect STAGE [--force]    (re)run the post-processing of one stage
    qhaflow reset STAGE                forget STAGE and the following ones
    qhaflow stages                     list the stages
"""

from __future__ import annotations

import argparse
import shutil
import sys
from importlib import resources
from pathlib import Path

from .config import load_config
from .stages import STAGES


def _engine(args):
    from .engine import Engine
    return Engine(load_config(args.config))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="qhaflow", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", default="qhaflow.yaml", help="config file (default: qhaflow.yaml)")
    # -c is accepted also after the sub-command: `qhaflow run -c file.yaml`
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-c", "--config", default=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="write a template configuration")
    s.add_argument("directory", nargs="?", default=".")

    s = sub.add_parser("run", help="advance the workflow", parents=[common])
    s.add_argument("--until", default=None, help="stop after this stage")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--retry-failed", action="store_true")
    s.add_argument("--from", dest="from_stage", default=None,
                   help="start from this stage, adopting the results of the previous ones")

    sub.add_parser("status", help="show progress", parents=[common])
    sub.add_parser("stages", help="list stages")
    for name in ("prepare", "collect", "reset"):
        s = sub.add_parser(name, parents=[common])
        s.add_argument("stage")
        if name == "collect":
            s.add_argument("--force", action="store_true")

    args = p.parse_args(argv)

    if args.cmd == "init":
        d = Path(args.directory)
        (d / "00_input").mkdir(parents=True, exist_ok=True)
        target = d / "qhaflow.yaml"
        if target.exists():
            print(f"{target} exists, not overwritten")
        else:
            src = resources.files("qhaflow") / "data" / "config_template.yaml"
            with resources.as_file(src) as f:
                shutil.copy(f, target)
            print(f"written {target}; put your pw.x input in {d / '00_input/pw.in'}")
        return 0
    if args.cmd == "stages":
        for st in STAGES:
            print(f"{st.name:<22} {st.description}")
        return 0

    eng = _engine(args)
    if args.cmd == "run":
        res = eng.run(until=args.until, dry_run=args.dry_run, retry_failed=args.retry_failed,
                      from_stage=args.from_stage)
        return 1 if res in ("failed", "submit-error") else 0
    if args.cmd == "status":
        print(eng.status())
        return 0
    if args.cmd == "prepare":
        eng.prepare_stage(args.stage)
        return 0
    if args.cmd == "collect":
        return 0 if eng.collect_stage(args.stage, force=args.force) == "done" else 1
    if args.cmd == "reset":
        eng.reset_stage(args.stage)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
