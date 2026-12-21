# Fictional Profile Evidence Retrieval — Recruitment RAG Demo

## Project context

This is a new, simplified example inspired by private recruitment platform work, not the original repository. All profiles are fictional. It is **not a candidate assessment, selection or hiring system**.

## Architecture

```mermaid
flowchart LR
 A[Fictional profile excerpts] --> B[Text index]
 Q[Role-related query] --> B
 B --> C[Retrieve matching excerpts]
 C --> D[Evidence and source IDs]
 D --> E[Manual review]
```

The tested offline demo uses TF-IDF cosine similarity, returns source IDs and excerpts, and produces a deterministic evidence summary. This is **retrieval, not an LLM-powered answer**. Similarity measures term overlap, not job fit, fairness, or candidate quality. Unknown queries with no matches abstain.

## Run the offline demo and optional API

```sh
pip install -r ../requirements.txt
python demo.py
uvicorn app:app --reload
```

Visit the local FastAPI interactive docs at `http://127.0.0.1:8000/docs` and try POST `/retrieve` with:

```json
{"query":"Python SQL time series forecasting RMSE","k":3}
```

[example_results.json](example_results.json) contains output from the tested offline example.

## Optional vector RAG

`optional_vector_rag.py` shows a LangChain/FAISS local vector index with sentence-transformer embeddings, retains source excerpts, and can optionally generate a grounded response with a small local model:

```sh
pip install langchain-community langchain-huggingface faiss-cpu sentence-transformers transformers torch
python optional_vector_rag.py "Find example Python forecasting evidence"
python optional_vector_rag.py "Find example Python forecasting evidence" --generate
```

These optional steps require external model downloads and were syntax-checked but not executed in the test environment. The generated response is unverified; compare every claim against the evidence. No real candidate information or ranking decision should be entered.

## Interview preparation / limitations

Explain parsing, chunking, embedding, indexing, retrieval, source attribution, hallucination evaluation and abstention. The demo does not parse actual resumes, measure ranking quality, guarantee fairness, or establish production readiness.
