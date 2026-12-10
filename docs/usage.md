# Local usage and deployment

RedTide is a research prototype for evidence-grounded harmful algal bloom mechanism reasoning.

## Local installation

Clone the repository, create a Python 3.12 virtual environment and install dependencies. For an API-free text workflow, the lightweight requirements file is sufficient. The full requirements include YOLO and local BGE embeddings.

```bash
git clone https://github.com/Dylan-Bean/redtide-agents.git
cd redtide-agents
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set LLM_PROVIDER=mock and RETRIEVAL_MODE=bm25 in the shell for an API-free run. Mock responses demonstrate routing and are not model-quality measurements. To use a real provider, copy .env.example to .env, configure a key and a supported model identifier, and set RETRIEVAL_MODE=hybrid. First-time BGE initialization may download weights.

```bash
python scripts/07_multi_agent_demo.py "为什么暴雨后一周容易发生赤潮？"
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Example 4 loads a synthetic microscopy image; Example 5 loads a public monitoring series. Expand the evidence provenance panel and download a JSONL trajectory. To use the OpenCV fallback without installing the full detector, set YOLO_WEIGHTS to a nonexistent local path.

## Container

```bash
docker build -t redtide-agents .
docker run --rm -p 127.0.0.1:8501:8501 redtide-agents
```

The container defaults to mock/BM25 and OpenCV. The application is intended for local or trusted single-user operation; deployment on an untrusted public network requires authentication, isolated upload storage, request limits, and per-session configuration. Do not expose an API key to clients.

## Optional features

- Local session memory: pass `--session research1` to the CLI. The bounded history stays in an ignored local directory and is only used when explicitly requested. It is contextual history, never proof of a current claim. Delete it with `--clear-session`.
- Model-based citation review: in a real-model run, expand the evidence panel and select review. It sends cited report segments and matching evidence to the configured provider; it is an additional model judgment, not independent ground truth.
- Evaluation: see [benchmark protocol](benchmark_protocol.md).
