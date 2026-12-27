# Technical case studies

**Bhagyashri Lakhadive** · Data science, statistical modeling, predictive analytics and applied AI

[← Project portfolio](../README.md) · [GitHub profile](https://github.com/BhagyashriLakhadive)

This collection documents business problems, analytical approaches, model evaluation and reproducible implementations across financial analytics, inventory management, restaurants, retail and document workflows. Select a project to read the case study, or jump directly to its technical artifacts.

## Forecasting & financial analytics

| Project | Technical focus | Artifacts |
|---|---|---|
| [Multi-company P&L forecasting](unlock-future-pnl-forecasting/) | Quarterly ETS/VAR forecasting pilot; proposed sparse and mixed-frequency private-company workflow with peer clustering and pooled models | [Quarterly notebook](unlock-future-pnl-forecasting/notebooks/01_listed_company_pnl_forecasting.ipynb) · [Sparse-history notebook](unlock-future-pnl-forecasting/notebooks/02_sparse_private_company_pnl_design.ipynb) · [Architecture](unlock-future-pnl-forecasting/docs/architecture.md) |
| [Demand forecasting and inventory planning](demand-forecasting-inventory/) | ARIMA, VAR, LSTM, ensemble validation, RMSE and R² | [Notebook](demand-forecasting-inventory/walkthrough.ipynb) |
| [Hybrid stock-price forecasting and news sentiment](financial-forecasting-sentiment/) | Sequential learning, market data and financial-news sentiment | [Notebook](financial-forecasting-sentiment/walkthrough.ipynb) |
| [Financial MIS predictive analytics](mis-predictive-analytics-dashboard/) | Forecast selection, intervals, KPIs and regression scenarios | [Notebook](mis-predictive-analytics-dashboard/walkthrough.ipynb) · [Dashboard HTML](mis-predictive-analytics-dashboard/dashboard.html) |

## Business analytics & machine learning

| Project | Technical focus | Artifacts |
|---|---|---|
| [Restaurant POS performance and menu engineering](restaurant-pos-menu-engineering/) | Data quality, menu contribution, demand patterns and sales forecasting | [Notebook](restaurant-pos-menu-engineering/walkthrough.ipynb) · [Original YKS reports](https://github.com/BhagyashriLakhadive/YKS-case-study-) |
| [Retail profitability classification](retail-profitability-classification/) | Loss risk, classification and decision threshold | [Notebook](retail-profitability-classification/walkthrough.ipynb) |

## Applied AI & document systems

| Project | Technical focus | Artifacts |
|---|---|---|
| [Recruitment document understanding](recruitment-rag-demo/) | Document retrieval, evidence grounding and API | [Notebook](recruitment-rag-demo/walkthrough.ipynb) |
| [Financial client onboarding](document-onboarding-workflow-demo/) | Document lifecycle, access scope and auditability | [Notebook](document-onboarding-workflow-demo/walkthrough.ipynb) |

## Engineering reference projects

These new AI-assisted, synthetic-data implementations demonstrate reproducible engineering workflows rather than prior production deployments.

| Project | Engineering focus |
|---|---|
| [Weekly demand forecasting service](forecasting-service/) | SQL ingestion and windows, chronological ML, baseline comparison, FastAPI, prediction logging, Docker Compose, optional local PostgreSQL and MLflow |
| [Evidence-grounded document QA](document-rag-service/) | TXT/PDF ingestion, chunking, retrieval metrics, citation checks, FastAPI, Docker and optional local Qdrant/Ollama |

[Invoice and payment-delay MIS analysis](https://github.com/BhagyashriLakhadive/MIS_analysis) is a separate business analytics case study; its source workbook is intentionally not published.

## Reproducibility

The public code is an collection of reference implementations using synthetic records or fictional metadata. It does not contain original company source code, private datasets, credentials or personal information. Reported historical project outcomes and the results of these reproducible experiments are distinct.

From this directory:

```bash
python -m pip install -r requirements.txt
python validate_examples.py
```

The validation script executes the seven shared examples directly from their corresponding Python scripts and refreshes their outputs and JSON results. The multi-company P&L case study has a separate execution environment and test suite; follow its [reproduction instructions](unlock-future-pnl-forecasting/README.md#reproduce). Optional external inference adapters have separate dependencies and are not part of the offline run. The shared forecasting and LSTM modules are lightweight, transparent reference implementations.

## Verification

```bash
python -m unittest -v test_forecasting
(cd recruitment-rag-demo && python -m unittest -v test_retrieval)
(cd document-onboarding-workflow-demo && python -m unittest -v test_workflow)
```

The checks cover metric calculations, chronological forecast boundaries, LSTM training, retrieval provenance, abstention, access scope, case transitions and local API responses.

