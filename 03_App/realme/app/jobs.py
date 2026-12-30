"""Tiny in-process job runner. One user, a handful of jobs, no broker needed."""
from __future__ import annotations
import json, threading, traceback, uuid
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


@dataclass
class Job:
    id: str
    kind: str
    label: str
    status: str = "queued"          # queued | running | done | error
    progress: float = 0.0
    log: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    created: str = field(default_factory=_now)

    def say(self, msg: str) -> None:
        self.log.append(f"{_now()}  {msg}")

    def public(self) -> dict:
        return {"id": self.id, "kind": self.kind, "label": self.label,
                "status": self.status, "progress": round(self.progress, 3),
                "log": self.log[-200:], "result": self.result,
                "error": self.error, "created": self.created}


class JobRunner:
    """
    Jobs survive an app restart.

    The job history, including each verification report, is saved to
    `state_path` so a restarted process still shows what finished. Rendered
    segments are recovered separately, via the ledger.
    """

    def __init__(self, state_path=None) -> None:
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self.state_path = Path(state_path) if state_path else None
        self._load()

    def _load(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            from realme.core.textio import read_text
            entries = json.loads(read_text(self.state_path))
            if not isinstance(entries, list):
                raise ValueError("expected a list of jobs")
        except Exception as e:
            import sys
            print(f"  [jobs] could not read {self.state_path.name} ({e}); "
                  f"starting with no job history", file=sys.stderr, flush=True)
            return
        for d in entries:
            try:
                job = Job(id=d["id"], kind=d["kind"], label=d["label"],
                          status=d["status"], progress=d.get("progress", 0.0),
                          log=d.get("log", []), result=d.get("result"),
                          error=d.get("error"), created=d.get("created", ""))
                # A job that was mid-flight when the process died did not
                # survive it. Say so, rather than showing it as still running.
                if job.status in ("queued", "running"):
                    job.status = "error"
                    job.error = "interrupted by an app restart"
                    job.say("Interrupted - the app restarted. Re-run to resume; "
                            "finished segments are reused from the ledger.")
                self.jobs[job.id] = job
            except Exception:
                continue                # one bad entry; keep the rest

    def _save(self) -> None:
        if not self.state_path:
            return
        # The worker thread and the submitting thread both save; on Windows
        # concurrent writes raise PermissionError on the open file. One
        # writer at a time, via a temp file.
        with self._lock:
            try:
                self.state_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.state_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(
                    [j.public() for j in list(self.jobs.values())[-60:]],
                    indent=2), encoding="utf-8")
                tmp.replace(self.state_path)
            except Exception:
                pass

    def submit(self, kind: str, label: str, fn: Callable[[Job], dict]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, label=label)
        with self._lock:
            self.jobs[job.id] = job

        def _run() -> None:
            job.status = "running"
            try:
                job.result = fn(job)
                job.progress = 1.0
                job.status = "done"
                job.say("Finished.")
            except Exception as exc:
                job.status = "error"
                # Surface the real message. Never a generic 'something failed'.
                job.error = f"{type(exc).__name__}: {exc}"
                job.say(f"FAILED — {job.error}")
                job.log.append(traceback.format_exc()[-1500:])
            finally:
                self._save()

        threading.Thread(target=_run, daemon=True).start()
        self._save()
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def recent(self, n: int = 25) -> list[dict]:
        return [j.public() for j in list(self.jobs.values())[-n:]][::-1]
