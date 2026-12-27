# Evidence-grounded document question answering

A local reference implementation for policy-document search and retrieval-augmented generation. It uses **five fictional policy documents**, not actual company files or applicant data. The assistant should return evidence with source IDs or explicitly abstain.

## Architecture

```
TXT / text-based PDF → page-linked overlapping chunks
                 → retrieval → evidence → citation-aware answer
                    ├─ TF-IDF (offline extractive baseline)
                    └─ local embeddings + Qdrant + Ollama LLM (optional)
                 → FastAPI → evidence and evaluation
```

## Run without a model download or paid API (Python 3.12)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py
python -m unittest discover -s tests -v
python -m uvicorn rag_service.api:app --host 127.0.0.1 --port 8001
```

Open http://127.0.0.1:8001/docs and POST `/ask` with:
```json
{"question":"What are standard payment terms?","k":3}
```

Try an unrelated question such as "What is Jupiter's orbital period?" The baseline extracts source evidence instead of inventing an answer. Health indicates the backend is configured; an actual query exercises retrieval.

## Results: offline retrieval only

| Metric | Result |
|---|---:|
| Answerable queries | 10 |
| Unanswerable queries | 3 |
| Hit@3 | 1.00 |
| MRR@3 | 1.00 |
| Unanswerable abstention | 3/3 |

See the [computed evaluation](example_retrieval_metrics.json). This small curated demonstration verifies behavior on known examples, not generalization. Hit@3 measures whether the labeled source appears in the first three results; MRR@3 rewards earlier ranking. It does not measure semantic correctness of generated answers.

## Optional real generative RAG, fully local

Install Ollama on your computer (https://ollama.com/). Ensure the local server is running; pull the models:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b
python -m pip install -r requirements-dense.txt
# Windows PowerShell:
$env:RAG_BACKEND="ollama"
# macOS/Linux instead: export RAG_BACKEND=ollama
python -m uvicorn rag_service.api:app --host 127.0.0.1 --port 8001
```

This backend uses a local embedding model, cosine similarity in a local in-memory Qdrant collection, and an LLM given the retrieved evidence. The service checks that generated source IDs refer to retrieved chunks. This check **does not prove factual entailment**: a model can cite the wrong evidence. Use a human review and separately evaluate faithfulness. Start with the offline baseline on a low-memory laptop; local model downloads and inference require additional disk/RAM and may be slow. Review model licenses before redistributing.

The Qdrant/LLM path is implemented but was not run against a real downloaded model in the development environment. Its citation validation was tested with a fake generator. No hosted LLM API, cloud account, or API key is required.

## Docker (offline baseline)

```bash
docker build -t document-qa-demo .
docker run --rm -p 127.0.0.1:8001:8001 document-qa-demo
```

The [first GitHub Actions run](https://github.com/BhagyashriLakhadive/projects/actions/runs/52126206672) successfully built the container and exercised the offline question API. The container serves the offline baseline only.

## Code and tests

- [Documents](rag_service/documents.py): TXT/PDF text extraction, page/chunk metadata and validated chunking.
- [Retrieval](rag_service/retrieval.py): sparse and optional dense vector retrieval.
- [Answering](rag_service/service.py): source-linked excerpts, threshold-based abstention and generated citation checks.
- [API](rag_service/api.py): typed read-only question endpoint.
- [Evaluation](evaluate.py) and [tests](tests/test_rag.py): labeled retrieval, abstention, API behavior, citation validation and optional Qdrant integration with mocked embeddings.

The offline tests passed locally. The optional Qdrant test was skipped locally because its dependency was absent, but all six tests (including the Qdrant integration with mocked embeddings) passed in GitHub Actions. The local index is rebuilt at startup/use, not persisted. Scanned PDFs need OCR (not included), and documents should be trusted and non-sensitive. Production readiness would require authentication, document-level authorizations, hardened ingestion, prompt-injection defenses, larger evaluation sets, monitoring, and a persistent index. This is an AI-assisted portfolio reference implementation, not a claim of deployed production experience.
