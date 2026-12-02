"""Workflow engine: advances the stages, submits SLURM job arrays and a
light 'driver' job that, once the arrays are over (afterany), calls
``qhaflow run`` again to collect, resubmit failed tasks or move on.

No process ever sits in a loop waiting for the queue (unlike the original
RunPhonons.py), and all phonon SCFs of all volumes go in the same array(s).
"""

from __future__ import annotations

import datetime
import json
import shlex
import shutil
import subprocess
import sys
from importlib import resources
from pathlib import Path

from . import slurm
from .backends import ASEBackend, for_dir
from .config import Config
from .stages import STAGE_NAMES, STAGES, Context, Stage, get_stage
from .state import State


class Engine:
    def __init__(self, cfg: Config, verbose: bool = True):
        self.cfg = cfg
        self.ctx = Context.from_config(cfg)
        self.state = State(cfg.root)
        self.verbose = verbose
        self.until: str | None = None

    # ------------------------------------------------------------------ #
    def log(self, msg: str) -> None:
        line = f"[qhaflow {datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        if self.verbose:
            print(line, flush=True)
        with open(self.state.dir / "qhaflow.log", "a") as f:
            f.write(line + "\n")

    def _rel(self, d: Path) -> str:
        return str(Path(d).resolve().relative_to(self.cfg.root.resolve()))

    def _stages_until(self, until: str | None) -> list[Stage]:
        if until is None:
            return list(STAGES)
        return STAGES[: STAGE_NAMES.index(get_stage(until).name) + 1]

    def task_dirs(self, stage: Stage) -> list[Path]:
        f = self.state.task_list_file(stage.name)
        if not f.is_file():
            return []
        return [self.cfg.root / l for l in f.read_text().split() if l]

    # ------------------------------------------------------------------ #
    def run(self, until: str | None = None, dry_run: bool = False, retry_failed: bool = False,
            from_stage: str | None = None) -> str:
        self.until = until
        with self.state.lock():
            if from_stage is not None and self._start_from(from_stage) != "ok":
                self.state.save()
                return "failed"
            if self.cfg.slurm.executor == "slurm" and self.state.jobs and not dry_run:
                active = slurm.active_jobs(self.state.jobs)
                if active:
                    self.log(f"jobs still in the queue: {sorted(active)}; nothing to do now")
                    return "waiting"
            self.state.data["jobs"] = []
            for st in self._stages_until(until):
                rec = self.state.stage(st.name)
                if rec["status"] in ("collected", "skipped"):
                    continue
                if rec["status"] == "failed":
                    if not retry_failed:
                        self.log(f"stage '{st.name}' FAILED: {rec['message']}")
                        self.log("fix the problem, then: qhaflow run --retry-failed")
                        self.state.save()
                        return "failed"
                    rec["attempts"] = {}
                    rec["status"] = "prepared" if self.state.task_list_file(st.name).is_file() else "pending"
                res = self._advance(st, rec, dry_run)
                self.state.save()
                if res != "done":
                    return res
            self.log("all requested stages completed" + (f" (until '{until}')" if until else ""))
            return "finished"

    def _advance(self, st: Stage, rec: dict, dry_run: bool) -> str:
        maxr = self.cfg.slurm.max_retries
        while True:
            if rec["status"] == "pending":
                self.log(f"[{st.name}] preparing: {st.description}")
                tasks = st.prepare(self.ctx)
                self.state.task_list_file(st.name).write_text(
                    "\n".join(self._rel(d) for d in tasks) + ("\n" if tasks else ""))
                rec["status"] = "prepared"
                self.state.save()
                self.log(f"[{st.name}] {len(tasks)} task(s)")
            tasks = self.task_dirs(st)
            pending = [d for d in tasks if not st.task_done(d)]
            if pending:
                att = rec["attempts"]
                over = [d for d in pending if att.get(self._rel(d), 0) > maxr]
                if over:
                    rec["status"] = "failed"
                    rec["message"] = (f"{len(over)} task(s) failed {maxr + 1} times, e.g. "
                                      f"{self._rel(over[0])} (see its pw.out / run.log)")
                    self.log(f"[{st.name}] {rec['message']}")
                    return "failed"
                if dry_run:
                    self._write_array_scripts(st, pending, rec, dry=True)
                    self.log(f"[{st.name}] dry run: {len(pending)} task(s) ready, scripts in "
                             f"{self.state.dir / 'scripts'}")
                    return "dry-run"
                before = {self._rel(d): att.get(self._rel(d), 0) for d in pending}
                for d in pending:
                    if before[self._rel(d)] > 0:
                        st.retry(self.ctx, d)
                if self.cfg.slurm.executor == "local" or self._inline(st):
                    for d in pending:
                        att[self._rel(d)] = before[self._rel(d)] + 1
                    self.state.save()
                    self._run_local(st, pending)
                    continue
                try:
                    self._submit(st, pending, rec)
                except RuntimeError as exc:
                    # nothing was queued: the attempts are not consumed
                    self.log(f"[{st.name}] SUBMISSION FAILED, nothing queued: {exc}")
                    self.log(f"[{st.name}] check the script with: sbatch --test-only "
                             f"{self.state.dir / 'scripts'}/{st.name}_s*_c0.sh")
                    return "submit-error"
                for d in pending:
                    att[self._rel(d)] = before[self._rel(d)] + 1
                return "submitted"
            if dry_run:
                self.log(f"[{st.name}] all tasks done; dry run stops before collecting")
                return "dry-run"
            return self._collect(st, rec)

    def _start_from(self, name: str) -> str:
        """Mark the stages before ``name`` as 'skipped', adopting the results
        already on disk, after checking that ``name`` has what it needs."""
        target = get_stage(name)
        before = STAGES[: STAGE_NAMES.index(target.name)]
        for st in before:
            try:
                notes = st.adopt(self.ctx)
            except Exception as exc:
                self.log(f"[{st.name}] cannot adopt existing results: {exc}")
                return "failed"
            for n in notes:
                self.log(f"[{st.name}] adopted: {n}")
        try:
            missing = [f for f in target.requires(self.ctx) if not Path(f).is_file()]
        except Exception as exc:
            missing = [str(exc)]
        if missing:
            self.log(f"cannot start from '{name}': {len(missing)} required file(s) missing, e.g.")
            for m in missing[:10]:
                self.log(f"    {m}")
            return "failed"
        for st in before:
            rec = self.state.stage(st.name)
            if rec["status"] != "collected":
                rec["status"] = "skipped"
                rec["message"] = "results adopted from disk (run --from)"
        rec = self.state.stage(target.name)
        if rec["status"] in ("collected", "skipped"):
            rec["status"] = "pending"
        self.log(f"starting from stage '{name}'")
        return "ok"

    def _collect(self, st: Stage, rec: dict) -> str:
        self.log(f"[{st.name}] collecting")
        try:
            out = st.collect(self.ctx)
        except Exception as exc:
            rec["status"] = "failed"
            rec["message"] = f"collect raised {type(exc).__name__}: {exc}"
            self.log(f"[{st.name}] {rec['message']}")
            return "failed"
        for w in out.get("warnings", []):
            self.log(f"[{st.name}] WARNING: {w}")
        if out.get("info"):
            self.log(f"[{st.name}] {out['info']}")
        if out.get("errors"):
            rec["status"] = "failed"
            rec["message"] = " | ".join(out["errors"])
            for e in out["errors"]:
                self.log(f"[{st.name}] ERROR: {e}")
            return "failed"
        rec["status"] = "collected"
        rec["message"] = ""
        return "done"

    # ------------------------------------------------------------------ #
    def _inline(self, st: Stage) -> bool:
        """ASE calculator with inline = true: run in this process, no sbatch."""
        c = self.cfg.calculator_for(st.name)
        return c.type == "ase" and c.inline

    def _mlip_files(self, backend) -> tuple[Path, Path, str]:
        """Worker script, model spec and python command for an ASE backend."""
        d = self.state.dir / "mlip"
        d.mkdir(exist_ok=True)
        worker = d / "qhaflow_mlip.py"
        with resources.as_file(resources.files("qhaflow") / "mlip.py") as f:
            shutil.copy(f, worker)
        spec = d / f"spec_{backend.name}.json"
        spec.write_text(json.dumps({"model": backend.spec.model, "kwargs": backend.spec.kwargs},
                                   indent=1))
        env = self.cfg.environment(backend.spec.environment)
        # with an environment, its `python`; otherwise the python running qhaflow
        python = "python" if env.strip() else shlex.quote(sys.executable)
        return worker, spec, python

    def _run_worker(self, st: Stage, tasks: list[Path]) -> None:
        backend = self.ctx.backend(st.name)
        if backend.kind != "ase":
            raise RuntimeError(f"[{st.name}] MLIP tasks found but the stage calculator is "
                               f"'{backend.name}' (type {backend.kind}): reset the stage")
        worker, spec, python = self._mlip_files(backend)
        manifest = self.state.dir / "tasks" / f"{st.name}_local.manifest"
        manifest.write_text("\n".join(str(d.resolve()) for d in tasks) + "\n")
        env = self.cfg.environment(backend.spec.environment)
        script = (f"set +e\n{env}\nset -e\n" if env.strip() else "") + \
            f"{python} {shlex.quote(str(worker))} --spec {shlex.quote(str(spec))} " \
            f"--manifest {shlex.quote(str(manifest))}\n"
        logf = self.state.dir / "logs" / f"mlip-{st.name}.log"
        self.log(f"[{st.name}] MLIP worker ({backend.spec.model}) on {len(tasks)} task(s), "
                 f"log: {logf}")
        with open(logf, "a") as log:
            subprocess.run(["bash", "-c", script], cwd=self.cfg.root, stdout=log,
                           stderr=subprocess.STDOUT)

    def _run_local(self, st: Stage, tasks: list[Path]) -> None:
        ase = [d for d in tasks if for_dir(d) is ASEBackend]
        if ase:
            self._run_worker(st, ase)
        tasks = [d for d in tasks if for_dir(d) is not ASEBackend]
        for i, d in enumerate(tasks, 1):
            self.log(f"[{st.name}] local run {i}/{len(tasks)}: {self._rel(d)}")
            with open(d / "run.log", "a") as log:
                subprocess.run(["bash", "run.sh"], cwd=d, stdout=log, stderr=subprocess.STDOUT)

    def _write_array_scripts(self, st: Stage, tasks: list[Path], rec: dict, dry: bool = False):
        cfg = self.cfg.slurm
        nsub = rec.get("submissions", 0) + (0 if dry else 1)
        profile = self.cfg.profile_for(st.name)
        backend = self.ctx.backend(st.name)
        if backend.kind == "ase":
            if any(for_dir(d) is not ASEBackend for d in tasks):
                raise RuntimeError(f"[{st.name}] QE task folders but the stage calculator is "
                                   f"'{backend.name}': reset the stage")
            worker, spec, python = self._mlip_files(backend)
            runner = slurm.mlip_runner(worker, spec, self.cfg.environment(backend.spec.environment),
                                       python)
            per = backend.spec.tasks_per_job or len(tasks)
        else:
            runner, per = slurm.QE_RUNNER, max(1, backend.spec.tasks_per_job)
        scripts = []
        size = max(1, cfg.max_array_size) * per          # tasks per array job
        for c, start in enumerate(range(0, len(tasks), size)):
            chunk = tasks[start:start + size]
            tag = f"{st.name}_s{nsub}_c{c}"
            manifest = self.state.dir / "tasks" / f"{tag}.manifest"
            manifest.write_text("\n".join(str(d.resolve()) for d in chunk) + "\n")
            script = self.state.dir / "scripts" / f"{tag}.sh"
            n_el = -(-len(chunk) // per)
            script.write_text(slurm.array_script(profile, f"qha-{st.name}", manifest, n_el,
                                                 cfg.max_concurrent, self.state.dir / "logs",
                                                 env=self.cfg.environment(profile.environment),
                                                 per_element=per, runner=runner))
            scripts.append(script)
        if "driver" not in cfg.profiles:
            raise KeyError("slurm.profiles.driver is required for the driver job")
        cmd = f"{cfg.driver_command} -c {self.cfg.path} run"
        if self.until:
            cmd += f" --until {self.until}"
        drv = self.state.dir / "scripts" / f"driver_{st.name}_s{nsub}.sh"
        dprof = cfg.profiles["driver"]
        drv.write_text(slurm.driver_script(dprof, "qha-driver", self.cfg.root, cmd, self.state.dir / "logs",
                                           env=self.cfg.environment(dprof.environment)))
        return scripts, drv

    def _submit(self, st: Stage, tasks: list[Path], rec: dict) -> None:
        scripts, drv = self._write_array_scripts(st, tasks, rec)
        ids: list[str] = []
        try:
            for s in scripts:
                ids.append(slurm.submit(s))
            drv_id = slurm.submit(drv, dependency=ids, dep_type="afterany")
        except RuntimeError:
            if ids:   # all or nothing: do not leave orphan arrays without a driver
                slurm.cancel(ids)
            raise
        rec["submissions"] = rec.get("submissions", 0) + 1
        rec["jobs"] = ids + [drv_id]
        self.state.data["jobs"] = ids + [drv_id]
        self.log(f"[{st.name}] submitted {len(tasks)} task(s) in array job(s) {ids}; "
                 f"driver job {drv_id} will continue the workflow")

    # ------------------------------------------------------------------ #
    def prepare_stage(self, name: str) -> None:
        st = get_stage(name)
        with self.state.lock():
            rec = self.state.stage(name)
            rec["status"] = "pending"
            self._advance_prepare_only(st, rec)
            self.state.save()

    def _advance_prepare_only(self, st: Stage, rec: dict) -> None:
        tasks = st.prepare(self.ctx)
        self.state.task_list_file(st.name).write_text("\n".join(self._rel(d) for d in tasks) + "\n")
        rec["status"] = "prepared"
        self.log(f"[{st.name}] prepared {len(tasks)} task(s)")

    def collect_stage(self, name: str, force: bool = False) -> str:
        st = get_stage(name)
        with self.state.lock():
            rec = self.state.stage(name)
            pending = [d for d in self.task_dirs(st) if not st.task_done(d)]
            if pending and not force:
                self.log(f"[{name}] {len(pending)} task(s) not finished (use --force to collect anyway)")
                return "pending"
            res = self._collect(st, rec)
            self.state.save()
            return res

    def reset_stage(self, name: str) -> None:
        get_stage(name)
        with self.state.lock():
            idx = STAGE_NAMES.index(name)
            for n in STAGE_NAMES[idx:]:
                self.state.data["stages"].pop(n, None)
                self.state.task_list_file(n).unlink(missing_ok=True)
            self.state.save()
        self.log(f"reset stages {STAGE_NAMES[idx:]} (folders are kept; finished tasks are reused)")

    def status(self) -> str:
        rows = [f"{'stage':<22}{'status':<11}{'done':>7}{'tasks':>7}{'retried':>9}  message"]
        for st in STAGES:
            rec = self.state.data["stages"].get(st.name, {"status": "pending", "attempts": {}, "message": ""})
            tasks = self.task_dirs(st)
            done = sum(st.task_done(d) for d in tasks) if tasks else 0
            retried = sum(1 for v in rec.get("attempts", {}).values() if v > 1)
            rows.append(f"{st.name:<22}{rec['status']:<11}{done:>7}{len(tasks):>7}{retried:>9}  "
                        f"{rec.get('message', '')[:120]}")
        jobs = self.state.jobs
        if jobs and self.cfg.slurm.executor == "slurm":
            try:
                act = slurm.active_jobs(jobs)
                rows.append(f"\nlast submitted jobs: {jobs}; still in queue: {sorted(act) or 'none'}")
            except Exception as exc:
                rows.append(f"\nlast submitted jobs: {jobs} (squeue unavailable: {exc})")
        return "\n".join(rows)
