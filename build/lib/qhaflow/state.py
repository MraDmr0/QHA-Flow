"""Workflow state in ``.qhaflow/state.json`` (guarded by an fcntl lock)."""

from __future__ import annotations

import contextlib
import fcntl
import json
from pathlib import Path


class State:
    def __init__(self, root: Path):
        self.dir = Path(root) / ".qhaflow"
        self.dir.mkdir(exist_ok=True)
        (self.dir / "logs").mkdir(exist_ok=True)
        (self.dir / "scripts").mkdir(exist_ok=True)
        (self.dir / "tasks").mkdir(exist_ok=True)
        self.path = self.dir / "state.json"
        self.data = json.loads(self.path.read_text()) if self.path.is_file() else {"stages": {}, "jobs": []}

    def stage(self, name: str) -> dict:
        return self.data["stages"].setdefault(
            name, {"status": "pending", "attempts": {}, "jobs": [], "message": "", "submissions": 0})

    @property
    def jobs(self) -> list[str]:
        return self.data.setdefault("jobs", [])

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)

    def task_list_file(self, stage: str) -> Path:
        return self.dir / "tasks" / f"{stage}.txt"

    @contextlib.contextmanager
    def lock(self):
        fh = open(self.dir / "lock", "w")
        try:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("another qhaflow process is running in this project")
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()
