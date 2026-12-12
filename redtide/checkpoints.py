"""Local synchronous LangGraph saver. One file per run, including pending fan-out writes."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver, CheckpointTuple, WRITES_IDX_MAP
from .config import TRACE_DIR


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str,
                                    ensure_ascii=False).encode()).hexdigest()


def checkpoint_path(name):
    root = Path(os.getenv("REDTIDE_CHECKPOINT_DIR", TRACE_DIR / "checkpoints"))
    return root / (fingerprint(name) + ".sqlite3")


@contextmanager
def exclusive(path):
    """Cross-process lease released automatically if the worker is killed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise RuntimeError("another worker owns this run") from exc
        yield


class GraphStore(BaseCheckpointSaver):
    """A single root graph per file. The graph has no nested subgraphs."""
    def __init__(self, path, signature, resume, trace):
        super().__init__()
        self.path, self.trace = path, trace
        with self.connection() as db:
            db.execute("CREATE TABLE IF NOT EXISTS run(signature TEXT, events TEXT)")
            db.execute("""CREATE TABLE IF NOT EXISTS steps(
                        id TEXT PRIMARY KEY, kind TEXT, body BLOB, meta TEXT, parent TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS pending(
                        step TEXT, task TEXT, idx INTEGER, channel TEXT, kind TEXT, body BLOB,
                        PRIMARY KEY(step,task,idx))""")
            row = db.execute("SELECT signature,events FROM run").fetchone()
            if row:
                if not resume:
                    raise ValueError("checkpoint exists; use --resume or change the checkpoint ID")
                if row[0] != signature:
                    raise ValueError("checkpoint inputs or model settings changed")
                trace.events = json.loads(row[1])
                trace.run_id = trace.events[0]["run_id"]
                trace.log("meta", "resume")
            else:
                db.execute("INSERT INTO run VALUES (?,?)", (signature, json.dumps(trace.events)))

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            yield db

    def _events(self, db):
        db.execute("UPDATE run SET events=?", (json.dumps(self.trace.events[:], default=str),))

    def put(self, config, checkpoint, metadata, new_versions):
        values = config["configurable"]
        kind, body = self.serde.dumps_typed(checkpoint)
        with self.connection() as db:
            db.execute("INSERT OR REPLACE INTO steps VALUES (?,?,?,?,?)",
                       (checkpoint["id"], kind, body, json.dumps(metadata, default=str),
                        values.get("checkpoint_id")))
            self._events(db)
        return {"configurable": {**values, "checkpoint_id": checkpoint["id"]}}

    def put_writes(self, config, writes, task_id, task_path=""):
        step = config["configurable"]["checkpoint_id"]
        with self.connection() as db:
            for index, (channel, value) in enumerate(writes):
                idx = WRITES_IDX_MAP.get(channel, index)
                op = "REPLACE" if idx < 0 else "IGNORE"
                db.execute(f"INSERT OR {op} INTO pending VALUES (?,?,?,?,?,?)",
                           (step, task_id, idx, channel, *self.serde.dumps_typed(value)))
            self._events(db)

    def get_tuple(self, config):
        values = config["configurable"]
        requested = values.get("checkpoint_id")
        with self.connection() as db:
            row = db.execute("SELECT * FROM steps WHERE ? IS NULL OR id=? ORDER BY id DESC LIMIT 1",
                             (requested, requested)).fetchone()
            if not row:
                return None
            step, kind, body, meta, parent = row
            pending = [(task, channel, self.serde.loads_typed((ty, blob)))
                       for task, channel, ty, blob in db.execute(
                           "SELECT task,channel,kind,body FROM pending WHERE step=? ORDER BY task,idx",
                           (step,))]
            def cfg(key):
                return {"configurable": {**values, "checkpoint_ns": "", "checkpoint_id": key}}
            return CheckpointTuple(config=cfg(step), checkpoint=self.serde.loads_typed((kind, body)),
                                   metadata=json.loads(meta), pending_writes=pending,
                                   parent_config=cfg(parent) if parent else None)
