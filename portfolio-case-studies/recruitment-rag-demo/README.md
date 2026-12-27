# Recruitment document understanding and evidence retrieval

## Project context

Recruitment workflows often require manually reviewing unstructured resumes, identifying role-relevant experience and locating supporting evidence. My research and design work explored LLMs, retrieval-augmented generation, vector databases and multi-step AI workflows to support these tasks.

## Architecture

```
Profile documents → section parsing → source-linked chunks
                 → retrieval index → scoped evidence retrieval
                 → grounded summary → human review
```

The public implementation focuses on traceable evidence rather than automated hiring decisions. Fictional documents are parsed into skills, project and experience sections. TF-IDF supplies a reproducible lexical retrieval baseline. Returned excerpts retain source IDs, and unsupported queries produce an explicit insufficient-evidence response.

## Artifacts

- [Executed notebook](walkthrough.ipynb): ingestion, indexed chunks, evidence retrieval, abstention and labeled retrieval evaluation (Hit@3 and MRR@3).
- [Retrieval module](retrieval.py): document parsing, profile scoping and structured extractive evidence.
- [FastAPI service](app.py): typed query validation and retrieval endpoint.
- [Optional dense retrieval and generation](optional_vector_rag.py): SentenceTransformers embeddings, FAISS cosine-equivalent retrieval and a local text-generation model.
- [Computed results](example_results.json): offline retrieval evaluation.

The offline experiment runs without a downloaded language model. The optional dense retrieval and generative path requires `sentence-transformers faiss-cpu transformers torch`, model downloads and separate evaluation; its generated summaries require verification against cited source excerpts.

The API can be run locally with `uvicorn app:app --reload` from this directory. The collection uses invented profiles, not applicant data; similarity is evidence relevance, not a candidate score. No autonomous screening, selection, rejection or production deployment is claimed.

## Results on the synthetic dataset

Across eight hand-labeled fictional test queries, Hit@3 was 1.00 and MRR@3 was 1.00. These are small, deliberately interpretable tests, not evidence of robust retrieval on real resumes.

For a separate end-to-end policy-document reference with optional local Qdrant and Ollama, see the [document QA service](../document-rag-service/).
