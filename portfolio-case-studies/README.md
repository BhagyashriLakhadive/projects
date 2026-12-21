# Data Science and AI Portfolio — Independent Case Studies

Six independently prepared, editable portfolio demonstrations inspired by the owner's professional and project experience. These are **not the original employer/client repositories**. Code is newly written, and executable examples use simulated data or fictional metadata. Results in each `example_results.json` are from that demonstration, not professional performance metrics.

| Project | Focus | Evidence |
| --- | --- | --- |
| [Financial forecasting with sentiment](financial-forecasting-sentiment/) | Time-series validation, MAPE, financial NLP | Executable baseline; optional LSTM/FinBERT extension |
| [Demand forecasting and inventory](demand-forecasting-inventory/) | Revenue/demand prediction, RMSE, R² | Synthetic model comparison and planning example |
| [Restaurant POS and menu engineering](restaurant-pos-menu-engineering/) | POS KPIs, menu contribution, pricing | Python, SQL, Power BI build notes; links to original public YKS case study |
| [Retail profitability classification](retail-profitability-classification/) | Logistic regression, random forest, loss risk | Holdout classification evaluation |
| [Recruitment retrieval/RAG demo](recruitment-rag-demo/) | Evidence retrieval, FastAPI, optional vector RAG | Offline example and optional extensions |
| [Document onboarding workflow](document-onboarding-workflow-demo/) | Workflow states, access checks, API | Metadata-only prototype, not production security |

## Related existing public work

- [Feynn Labs internship portfolio](https://github.com/BhagyashriLakhadive/feynn-labs-internship-) — existing market segmentation and pricing work; not duplicated here.

## Getting started

Use Python 3.10+ in a fresh environment. From this folder:

```sh
python -m venv .venv
# Activate the environment (Windows PowerShell: .venv\Scripts\Activate.ps1)
pip install -r requirements.txt
python validate_examples.py
```

Every project can also be run with `python demo.py` from its own directory. The first four have starter notebooks. Optional neural/embedding demos need additional libraries and model downloads; read their individual instructions first.

## Portfolio disclosure and review

- No original employer/client source code, raw confidential data, credentials or proprietary documents were copied into these demos.
- Results are independently generated and must not be represented as the original projects' results.
- The existing public YKS repository is linked rather than duplicating its documents.
- The recruitment and onboarding tools use fictional examples only; they are learning prototypes, not production systems.
- These are editable initial demonstrations prepared with AI assistance. Review, adapt and understand each implementation before presenting it as your own work, and publish additional information only if you have permission to share it.
