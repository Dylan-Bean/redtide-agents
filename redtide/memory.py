"""Opt-in local session history (not a scientific evidence source)."""
import json
import re
from .config import ROOT
from .context import pack

class SessionMemory:
    def __init__(self, session, root=None):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session):
            raise ValueError("session must contain only letters, digits, _ or -")
        self.path = (root or ROOT / "sessions") / (session + ".json")

    def load(self):
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("invalid session history")
        return data[-5:]

    def context(self):
        return pack(list(reversed(self.load())), 3000)

    def append(self, state):
        item = {"question": state.get("question", "")[:500],
                "report_excerpt": state.get("report", "")[:1000],
                "audit_status": state.get("audit_status", "unknown"),
                "cited_ids": state.get("citation_check", {}).get("cited_ids", [])}
        data = (self.load() + [item])[-5:]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def clear(self):
        self.path.unlink(missing_ok=True)
