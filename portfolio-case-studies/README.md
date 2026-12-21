# Data science, machine learning & applied AI portfolio

**Bhagyashri Lakhadive** | Statistical modeling · Predictive analytics · Applied AI · Data-driven decision support

This collection documents business problems, analytical approaches, model evaluation and reproducible implementations across retail, restaurants, financial analytics, inventory management and document workflows. Each project has its own technical case study and executed notebook.

| Project | Focus | Technical artifacts |
|---|---|---|
| [Restaurant POS performance and menu engineering](restaurant-pos-menu-engineering/) | Data quality, pricing decisions, demand patterns, sales forecasting | [Analysis notebook](restaurant-pos-menu-engineering/walkthrough.ipynb) |
| [Hybrid stock-price forecasting and news sentiment](financial-forecasting-sentiment/) | Sequential learning, market data, sentiment fusion | [Modeling notebook](financial-forecasting-sentiment/walkthrough.ipynb) |
| [Demand forecasting and inventory planning](demand-forecasting-inventory/) | ARIMA, VAR, LSTM and ensemble validation | [Modeling notebook](demand-forecasting-inventory/walkthrough.ipynb) |
| [Retail profitability classification](retail-profitability-classification/) | Loss risk, classification, decision threshold | [Analysis notebook](retail-profitability-classification/walkthrough.ipynb) |
| [Recruitment document understanding](recruitment-rag-demo/) | Document retrieval, evidence grounding, API | [Retrieval notebook](recruitment-rag-demo/walkthrough.ipynb) |
| [Financial client onboarding](document-onboarding-workflow-demo/) | Document lifecycle, access scope, auditability | [Workflow notebook](document-onboarding-workflow-demo/walkthrough.ipynb) |
| [Financial MIS predictive analytics](mis-predictive-analytics-dashboard/) | Forecast model selection, intervals, KPIs, scenarios | [Analytics notebook](mis-predictive-analytics-dashboard/walkthrough.ipynb) · [Dashboard HTML](mis-predictive-analytics-dashboard/dashboard.html) |

## Reproducibility

The public code is an independently reconstructed implementation using synthetic records or fictional metadata. It does not contain original company source code, private datasets, credentials or personal information. Reported historical project outcomes and the results of these reproducible experiments are distinct.

From this directory:

```bash
python -m pip install -r requirements.txt
python validate_examples.py
```

The validation script executes every notebook directly from its corresponding Python script and refreshes the actual outputs and JSON results. Optional external inference adapters have separate dependencies and are not part of the offline run. The shared forecasting and LSTM modules are lightweight, transparent reference implementations.

## Verification

```bash
python -m unittest -v test_forecasting
(cd recruitment-rag-demo && python -m unittest -v test_retrieval)
(cd document-onboarding-workflow-demo && python -m unittest -v test_workflow)
```

The checks cover metric calculations, chronological forecast boundaries, LSTM training, retrieval provenance, abstention, access scope, case transitions and local API responses.
