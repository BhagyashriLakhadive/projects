# Retail Profitability Prediction and Customer Analytics

## Project context

Independent implementation to demonstrate classification of loss-making retail transactions, inspired by a portfolio project. The data and results here are simulated and should not be confused with the original work.

## Objective

Flag transactions with higher simulated risk of a realized loss using information assumed to be available before completion. This can support analytical review; it is not an automated pricing decision.

## Methodology

- Generate fictional transactions with product category, channel, planned unit price, quantity, discount and delivery distance.
- Define a synthetic loss label based on realized costs and simulated return loss; **do not include realized cost, realized margin, or the target in features**.
- Stratify an 80/20 train/test split; fit preprocessing only on train.
- Compare most-frequent-class baseline, Logistic Regression and Random Forest.
- Report accuracy alongside balanced accuracy, precision, recall, F1 for loss-making class, ROC-AUC, and confusion matrix (labels: non-loss, loss).

## Run

```sh
pip install -r ../requirements.txt
python demo.py
```

- [walkthrough.ipynb](walkthrough.ipynb)
- [example_results.json](example_results.json) — independent simulated results, not any historical project accuracy.

## Interview preparation / limitations

Explain why accuracy alone may hide missed loss cases, the cost of false negatives and false positives, threshold selection on validation data, class imbalance, target leakage, and how a real time-dependent process may require temporal validation. No production risk or profitability performance is claimed.
