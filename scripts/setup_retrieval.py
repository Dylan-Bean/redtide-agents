"""Install validated source data and warm the BGE model, then atomically enable retrieval.

python scripts/setup_retrieval.py --model-source hf-mirror
python scripts/setup_retrieval.py --input expanded.jsonl --model-source huggingface
python scripts/setup_retrieval.py --model-source modelscope  # requires pip install modelscope
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SHA = "e19032fea5d44607a7139bdad2a363db5241fb8d27d9abeb6942f239828c662a"
MODEL = "BAAI/bge-small-zh-v1.5"
TARGET = ROOT / "knowledge/expanded.jsonl"


def validate(raw):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected corpus digest. Keep the original binary bytes including LF line endings.")
    records = [json.loads(s) for s in raw.decode("utf8").splitlines() if s.strip()]
    if len(records) != 400 or len({e["id"] for e in records}) != 400:
        raise ValueError("Expected 400 unique records")
    if sum(bool(e.get("source_url") and e.get("license")) for e in records) < 360:
        raise ValueError("Missing source or license metadata")
    return records


def get_data(source, staging):
    if source is None and TARGET.exists():
        source = TARGET
    if source is None:
        subprocess.run(["gh", "run", "download", "48835395530", "--repo", "Dylan-Bean/redtide-agents",
                        "--name", "expanded-corpus-candidate", "--dir", str(staging)], check=True, timeout=120)
        source = staging / "expanded.jsonl"
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            choices = [f for f in archive.infolist() if Path(f.filename).name == "expanded.jsonl"]
            if len(choices) != 1 or choices[0].file_size > 20_000_000:
                raise ValueError("Expected exactly one expanded.jsonl under 20 MB")
            return archive.read(choices[0])
    return source.read_bytes()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="Official artifact ZIP or unmodified expanded.jsonl")
    p.add_argument("--model-source", choices=("hf-mirror","huggingface","modelscope"), default="huggingface")
    args = p.parse_args()
    if os.getenv("KB_CORPUS") and Path(os.environ["KB_CORPUS"]).resolve() != TARGET.resolve():
        p.error("Unset KB_CORPUS to activate the candidate")
    if args.model_source == "hf-mirror":
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    with TemporaryDirectory(dir=TARGET.parent) as folder:
        staging = Path(folder)
        raw = get_data(args.input, staging)
        records = validate(raw)
        if TARGET.exists() and TARGET.read_bytes() != raw:
            raise FileExistsError("Existing custom expanded.jsonl left unchanged")
        source = staging / "validated.jsonl"
        source.write_bytes(raw)
        from redtide.kb import KnowledgeBase
        from redtide.config import KB_CORPUS
        if os.getenv("KB_CORPUS") and KB_CORPUS != TARGET.resolve():
            p.error("Unset KB_CORPUS in .env for automatic activation")
        if args.model_source == "modelscope":
            from modelscope import snapshot_download
            from sentence_transformers import SentenceTransformer
            path = snapshot_download(MODEL)
            model = SentenceTransformer(path, trust_remote_code=False)
            model.save_pretrained(str(ROOT / "knowledge/index/bge-small-zh-v1.5"), safe_serialization=True)
        kb = KnowledgeBase(corpus=source)
        kb.build()
        assert len(kb.matrix) == len(records)
        for q in ("暴雨径流", "dissolved oxygen"):
            hits = kb.search(q, mode="hybrid")
            if not hits or not all("fused_score" in row for row in hits):
                raise RuntimeError("Hybrid smoke check failed")
            print(q, [row["id"] for row in hits])
        if not TARGET.exists():
            os.replace(source, TARGET)
        print("Restart Streamlit and MCP to use", TARGET, kb.stats(), "index:", kb.index_file)


if __name__ == "__main__":
    main()
