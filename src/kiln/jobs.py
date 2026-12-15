"""Background execution of Vivado commands.

Synthesis and implementation can run far longer than an LLM tool call may
block, so every run is a Job: started in a thread, logged to a file, and
polled with job_status.  Jobs live in this process, so a job started by another
process (a `kiln call` that outlived its caller) is only reachable through the
record each job writes to <project>/build/jobs/<id>.json: id, kind, status,
times, log path and pids.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

JOBS_DIR = Path("build") / "jobs"


@dataclass
class Step:
    name: str
    argv: list[str]
    cwd: Path
    ignore_failure: bool = False    # a non-zero exit does not stop the job (a sweep goes on to its next point)


@dataclass
class Job:
    id: str
    kind: str
    project_root: Path
    steps: list[Step]
    log_path: Path
    timeout: float
    finalize: Callable[["Job"], dict[str, Any]]
    status: str = "running"  # running | succeeded | failed | timeout | cancelled
    returncode: int | None = None
    started: float = field(default_factory=time.time)
    ended: float | None = None
    result: dict[str, Any] | None = None
    done: threading.Event = field(default_factory=threading.Event)
    cancel_requested: bool = False
    _proc: subprocess.Popen | None = None

    @property
    def elapsed(self) -> float:
        return round((self.ended or time.time()) - self.started, 1)


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def record_path(job: Job) -> Path:
    return job.project_root / JOBS_DIR / f"{job.id}.json"


def write_record(job: Job) -> None:
    """Persist what another process would need to report this job. Never fails the job."""
    rec = {
        "job_id": job.id,
        "kind": job.kind,
        "status": job.status,
        "started": round(job.started, 1),
        "ended": None if job.ended is None else round(job.ended, 1),
        "elapsed_seconds": job.elapsed,
        "log": str(job.log_path),
        "pid": job._proc.pid if job._proc else None,       # the EDA process, not this one
        "host_pid": os.getpid(),                            # the kiln process that owns the job
    }
    if job.result is not None:
        rec["ok"] = job.result.get("ok")
        if job.result.get("error"):
            rec["error"] = job.result["error"]
    try:
        path = record_path(job)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=1) + "\n")
    except OSError:
        pass


def find_record(root: Path, job_id: str) -> dict[str, Any] | None:
    """The record of `job_id` under any project of `root`, up to two directory levels down."""
    if not job_id.isalnum():
        return None
    for pattern in ("*", "*/*"):
        for f in root.glob(f"{pattern}/{JOBS_DIR}/{job_id}.json"):
            try:
                return json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
    return None


def _kill(proc: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def running_for(self, root: Path) -> Job | None:
        for j in self._jobs.values():
            if j.project_root == root and not j.done.is_set():
                return j
        return None

    def start(self, job: Job) -> Job:
        with self._lock:
            busy = self.running_for(job.project_root)
            if busy:
                raise RuntimeError(busy.id)
            self._jobs[job.id] = job
        job.log_path.parent.mkdir(parents=True, exist_ok=True)
        write_record(job)
        threading.Thread(target=self._run, args=(job,), daemon=True, name=f"job-{job.id}").start()
        return job

    def cancel(self, job: Job) -> None:
        job.cancel_requested = True
        if job._proc and job._proc.poll() is None:
            _kill(job._proc)

    def _run(self, job: Job) -> None:
        deadline = job.started + job.timeout
        final = "succeeded"
        try:
            with open(job.log_path, "w", errors="replace") as log:
                for step in job.steps:
                    if job.cancel_requested:
                        final = "cancelled"
                        break
                    log.write(f"@@STEP {step.name}\n")
                    log.flush()
                    try:
                        proc = subprocess.Popen(
                            step.argv, cwd=step.cwd, stdout=log, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=(os.name == "posix"),
                        )
                    except OSError as e:
                        log.write(f"@@FATAL could not start {step.argv[0]}: {e}\n")
                        final = "failed"
                        break
                    job._proc = proc
                    try:
                        rc = proc.wait(timeout=max(1.0, deadline - time.time()))
                    except subprocess.TimeoutExpired:
                        _kill(proc)
                        proc.wait()
                        final = "timeout"
                        break
                    job.returncode = rc
                    if job.cancel_requested:
                        final = "cancelled"
                        break
                    if rc != 0 and not step.ignore_failure:
                        final = "failed"
                        break
        finally:
            job.ended = time.time()
            job.status = final  # only now: while running, status stays "running"
            try:
                job.result = job.finalize(job)
            except Exception as e:  # never leave a job without a result
                job.result = {"ok": False, "status": job.status, "error": f"internal error while collecting results: {e!r}"}
            write_record(job)
            job.done.set()


MANAGER = JobManager()
