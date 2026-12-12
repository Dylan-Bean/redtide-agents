"""Read newline-delimited station packets from stdin, or accept local HTTP POST."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redtide.sensors import Gateway, diagnose
from redtide.sensor_http import server


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, help="listen on loopback instead of reading stdin")
    p.add_argument("--db", default=ROOT / "sessions/sensors.sqlite")
    p.add_argument("--frames", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--diagnose", choices=["flagged", "all"])
    args = p.parse_args()
    gateway = Gateway(args.db, args.frames, args.weights)
    if args.diagnose:
        from redtide.kb import KnowledgeBase
        from redtide.config import RETRIEVAL
        kb = KnowledgeBase(provider=RETRIEVAL.embedding_provider)

    def ingest(packet):
        result = gateway.ingest(packet)
        if args.diagnose and not result["duplicate"] and (args.diagnose == "all" or result["flagged"]):
            try:
                run = diagnose(result, kb)
                result["diagnosis"] = {k: run["state"].get(k) for k in
                                       ("report", "audit_status", "missing_evidence", "error")}
                result["trace_id"] = run["trace"].run_id
            except Exception as error:
                result["diagnosis"] = {"error": type(error).__name__}
        return result

    if args.port is not None:
        with server(args.port, os.getenv("REDTIDE_GATEWAY_TOKEN"), ingest) as http:
            http.serve_forever()
    else:
        for line in sys.stdin:
            if line.strip():
                print(json.dumps(ingest(json.loads(line)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
