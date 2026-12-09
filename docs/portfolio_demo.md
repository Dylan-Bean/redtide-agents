# Interview demo | RedTide

This is a research/teaching prototype, not an operational environmental alert system.

## 5-minute live walkthrough

1. Launch Streamlit locally (commands below). Show backend status and choose an example.
2. Example 1: show hybrid RAG, parallel physical/ecological nodes, causal node and audit.
3. Example 4 or 5: load the bundled synthetic image or public monitoring CSV. Show the structured observations entering shared state.
4. Expand Evidence provenance and the multi-agent trajectory. Download the actual JSONL trace.
5. Explain the audit failure/retry boundary and benchmark methodology. Do not present mock output as LLM quality.

## Setup (PowerShell)

```powershell
git clone -b portfolio-demo https://github.com/Dylan-Bean/redtide-agents.git
cd redtide-agents
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:LLM_PROVIDER="mock"
$env:RETRIEVAL_MODE="bm25"
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

For bash: create/activate the venv, export LLM_PROVIDER=mock and RETRIEVAL_MODE=bm25, then run the same Streamlit command using python. For real inference, configure your own API credentials in an ignored .env, select the real provider, and use hybrid retrieval. First BGE use may download model weights; mock+BM25 does not require the embedding model. YOLO uses bundled teaching weights.

## What to emphasize

- Controlled state graph, parallel workers and bounded audit feedback, not free-form agent chat.
- Reusable tools through both in-process function calling and MCP.
- Real data provenance plus synthetic visual evidence, not validated real-world species recognition.
- Audit and citation checks are separate: audit is an LLM decision; run-scoped IDs are deterministic; lexical overlap only prioritizes review.
- Evaluation compares the same tasks and reports resource usage; a rule-based judge is not scientific correctness.
